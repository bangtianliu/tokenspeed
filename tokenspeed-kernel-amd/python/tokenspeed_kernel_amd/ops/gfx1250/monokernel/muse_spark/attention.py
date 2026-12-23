# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Attention of one Muse Spark rank: ``kv_heads(world)`` KV heads (4 at TP4,
2 at TP8) of 8 q heads each.

The gfx950 module (``ops/gfx950/monokernel/muse_spark/attention.py``) on
gfx1250: WMMA instead of MFMA, and whole KV pages through a TDM ring instead
of direct-to-LDS copies. The launch's rows are the consecutive tokens of one
or more requests (``Plan.chain`` a request); row ``t`` of a request is its
token at position ``L0 + t``.

* head, a task per KV head of a row: KV head ``g``. The per-head RMS norm of k in FP32
  (gain 1), interleaved RoPE (GPT-J pairs) on sliding layers, one rounding
  to the cache's dtype (BF16, or FP8 e4m3 at unit scale); the rotated k and
  the raw v go to the KV cache slot of the row's token.
* attn, ``kv_heads SPLITS`` tasks a request: KV head ``g``, split ``s``, for every
  row of the request. A task forms the rotated q of its 8 q heads of every
  row (q gain 5.473), one WMMA row per (row, head), and the launch's k and v
  itself from the projection, rounded to the cache's dtype as head rounds
  them: a CTA never reads another CTA's plain store of the same launch.
  Row ``t`` attends keys ``max(0, L0 + t - WINDOW + 1) .. L0 + t`` (from 0
  on a full layer). The splits share the pages of the cached keys before
  ``L0`` (from row 0's first key), a whole number of pages each; a page's
  K and V tiles come through a ring of ``NBUF`` pages (``FULL_NBUF`` on a
  full layer), so all but one load while one is computed, and those load
  before the projection's poll. A full layer's one pass at 5-8 rows
  pipelines its pages by one (the next page's q.k after this page's p.v)
  through a ring of ``FULL_NBUF + 1``. The keys and values widen to BF16
  (exactly, from FP8) for BF16 WMMAs. The cached keys take a base-2
  softmax of fixed reference 0 (no running maximum: the norms bound a
  score, see attn_stage), with no masks
  on a page every row sees in full. The last split also takes the
  launch's tokens, as one more page, continuing it as an online softmax.
  A task publishes FP32 ``acc / l`` and the LSE of its 8 q heads of each
  row (an empty split ``-inf``) as plain words, then one flag.
* merge, a task per q head of a row (32 at TP4, 16 at TP8): after the splits' flags, the LSE
  merge, BF16, then the gated head norm ``bf16(v rsqrt(mean(v^2) + eps)
  sigmoid(gate))``, put in ``z`` for the output projection.

The projection is the qkvg stage's four FP32 K-quarter partial sums: a
value is their sum in quarter order, rounded to BF16.

Tree verify (``tree_mask``, DFlash2 lattice trees): a request's rows are the
nodes of a token tree, root first, rather than a chain. Row ``t`` is at
position ``seq_len[t] - 1 = L0 + depth(t)`` (head_stage already writes its k
there), and ``tree_mask[t]`` (int64) has bit ``u`` set when row ``u`` is
``t`` or one of its ancestors. attn then rotates q and the launch's k by the
row's depth, starts a sliding window at ``L0 + depth(t) - WINDOW + 1``, and
lets row ``t`` see launch token ``u`` iff bit ``u`` is set. The cached keys
before ``L0`` are every row's prefix, as for a chain. Without ``tree_mask``
the stage compiles to the chain code; a chain-shaped mask gives the chain's
values bit for bit.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mailbox, trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import dims
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import HEAD_DIM
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.qkvg import (
    KSPLIT,
    NEXT_KSPLIT,
    proj_words,
)

cdna5 = gl.amd.cdna5
tdm = cdna5.tdm

HEAD = HEAD_DIM
# q heads a KV head: 8 at any group size.
GROUP = gl.constexpr(dims.HEADS // dims.KV_HEADS_ALL)
PAGE = gl.constexpr(64)  # tokens a KV page, and the keys of a step
NBUF = gl.constexpr(3)
# A full layer's ring: its splits stream many pages each, and a split's page
# loop is bound by its loads' latency, not by bandwidth (~20 GB/s a CTA at
# TP8 131k, 2.1 TB/s in all). Two more pages in flight: attention ended
# ~0.7-1.0 us earlier at TP8 131k r8 (in-process A/B with swapped arms,
# bit-identical outputs); 6 gained no more. A sliding split takes about one
# page, so its ring stays at NBUF.
FULL_NBUF = gl.constexpr(5)
# A full layer reads each request's whole cache once a step (~67 MB a 131k request on a TP4 rank, FP8): loaded
# non-temporal, as the weight streams are (gemv.WEIGHT_CACHE), so it does not evict the activations and scratch the
# stages hand off through, nor the sliding layers' windows. A sliding layer keeps the default policy: its window is
# read again next step, and with the weights non-temporal it can stay cached in between.
KV_CACHE = gl.constexpr(".cs")
# Fewest pages per split for the two-group one-pass loop (attention_stage).
BATCH_MIN_PAGES = gl.constexpr(8)  # pages in LDS: two load while one is computed
WINDOW = 2048  # a sliding layer attends the last 2048 positions, its own included
EPS = gl.constexpr(1e-5)
Q_GAIN = gl.constexpr(5.473006248474121)  # qk_scale_factor as an FP32 norm gain
QK_SCALE = gl.constexpr(0.125 * 1.4426950408889634)  # exp2 softmax of q.k / 8
# A sliding layer's window is 32 pages: 1 a split. Measured faster than 8, 16
# or 64 splits at 1, 8 and 16 rows (more CTAs share the window's loads; the
# merge stays short). A full layer's 64 splits of 4 KV heads fill the
# 256-CTA grid for one request at TP4.
SLIDING_SPLITS = 32
# A full layer's splits by group size: 64 splits of TP4's 4 KV heads fill
# the 256-CTA grid. At TP8, 64 splits of its 2 KV heads took half the grid;
# 128 fill it, halving each split's pages: attention ended ~1.4-1.9 us
# earlier at 131k r8 (in-process A/B with swapped arms), although 32 of the
# splits start behind gatec (_late_splits) and the merge sums twice the
# partials. Another summation order than 64 splits.
FULL_SPLITS = {4: 64, 8: 128}
# On (merge_wave0 leaves sliding one-row launches out): the merge's split
# flags are polled by wave 0 alone, while
# the CTA's other waves wait at the barrier after the poll (the flag-poll rule
# of docs/design/monokernel.md), and each split's flag sits on its own cache
# line of ``pflag``. Every wave then loads the partials past the caches and
# loads the gate's pairs again, so no value comes from the poll's outputs.
# The same words in the same reduction order: bit for bit the default path.
# Off: one poll in which every wave spins on its splits' flags and the gate.
MERGE_WAVE0_POLL = gl.constexpr(True)
# Bytes of a cache line (gfx1250's L2 line) and of a tagged pair, and the
# pairs of a line: the flag stride of ``pflag`` under the knob.
CACHE_LINE_BYTES = 128
PAIR_BYTES = 8
LINE_PAIRS = gl.constexpr(CACHE_LINE_BYTES // PAIR_BYTES)


@gluon.constexpr_function
def merge_wave0(plan, splits):
    """Whether a launch of ``plan`` (``splits`` attention splits a request)
    takes the wave-0 merge poll: under ``MERGE_WAVE0_POLL``, every launch
    but a sliding one of one row and a full one of more than 8 rows. Span
    change, one rank at TP8, 16-block A/Bs: sliding 1 row +0.45 us,
    8 rows -0.85, 16 rows -4.6 and -4.9 (two runs); full 1 row -0.30,
    8 rows -0.44, 16 rows +0.55. A sliding launch has fewer splits
    than a full one. Off at TP8 (world 8): two-box TP8 ABBA over cut 1,
    8 rows hand-off, the merge ends 0.5-0.8 us sooner but the combine
    1-2 us later (+0.1 us sliding, +0.6 full a launch), while one rank
    alone showed a gain. ``pflag`` keeps the knob's stride in every
    launch, so all kinds lay out the scratch alike."""
    world = schedule.world(plan)
    full = int(splits) == FULL_SPLITS[world]
    rows = schedule.rows(plan)
    return (
        bool(MERGE_WAVE0_POLL.value)
        and world != 8
        and (rows <= 8 if full else rows > 1)
    )


def pflag_stride() -> int:
    """Pairs from one split's flag to the next in ``pflag``: a cache line
    each under ``MERGE_WAVE0_POLL``, else adjacent."""
    return int(LINE_PAIRS) if MERGE_WAVE0_POLL.value else 1


@gluon.constexpr_function
def _wave_all_layout(n, num_warps):
    """A 1-D layout of ``n`` elements that every wave holds whole (``n /
    32`` a lane, or replicated lanes when ``n < 32``), so one wave can poll
    all of them."""
    return gl.BlockedLayout([max(n // 32, 1)], [32], [num_warps], [0])


def full_splits(world: int) -> int:
    """Splits of each request's attention on a full layer of a rank of
    ``world`` (:data:`FULL_SPLITS`)."""
    return FULL_SPLITS[dims.check_world(world)]


# A launch of more than one request gives each request's sliding window
# fewer splits, so its attention tasks stay on as few CTAs as one request's
# 32 do (4 heads x 32 = 128, CTAs 0 .. 127): at 16 rows of two 8-token
# requests, 32 splits a request put 64 of the 256 tasks on CTAs 192 .. 255
# behind the gate's weight stream, and the merge waited on them (per-CTA
# traces: attn END 11.6 us there vs 8.5 us on the others). The merge then
# sums 16 partials a request, not 32: another summation order, so such
# launches are not bit-identical to 32 splits. At least 16 (2 pages a
# split): fewer was not measured.
SLIDING_MIN_SPLITS = 16


def sliding_splits(rows: int, chain: int) -> int:
    """Splits of each request's attention on a sliding layer, in a launch of
    ``rows`` rows of requests of ``chain`` tokens: a power of two, a
    multiple of ``KV_HEADS``."""
    if chain < 1 or rows < chain or rows % chain:
        raise ValueError(f"a launch serves whole requests, got {rows} rows of {chain}")
    return max(SLIDING_SPLITS // (rows // chain), SLIDING_MIN_SPLITS)


def regions(splits: int, world: int) -> tuple[tuple[str, int], ...]:
    heads, kv = dims.q_heads_of(world), dims.kv_heads_of(world)
    group, head = int(GROUP), int(HEAD)
    return (
        ("part", splits * kv * group * head),  # FP32 words (half the region)
        ("lse", splits * heads),  # FP32 words (half the region)
        # a flag per attn task, in its request's first row (pflag_stride apart)
        ("pflag", splits * kv * pflag_stride()),
        ("z", heads * head // 2),  # BF16 pairs
        ("qn", heads * head // 2),  # normed, rotated q: BF16 pairs (head_stage)
        (
            "kvn",
            kv * head,
        ),  # k then v of each KV head as the cache holds them: BF16 pairs
    )


def stages(
    bases: dict[str, int], splits: int, rows: int, chain: int, own: bool, world: int
) -> tuple[Stage, ...]:
    """Head, attn and merge of ``rows`` token rows (requests of ``chain``
    tokens), placed by ``bases``. ``own``: the projection comes from the
    launch's qkvg stage, not from the previous launch (``proj_in``)."""
    head, attn, merge = placement(bases, ("head", "attn", "merge"))
    proj = ("qkvg",) if own else ()
    kv_heads = dims.kv_heads_of(world)
    return (
        Stage("head", kv_heads * rows, head, reads=proj, writes=("qn", "kvn")),
        Stage(
            "attn",
            rows // chain * kv_heads * splits,
            attn,
            reads=proj + ("qn", "kvn"),
            writes=("part", "lse", "pflag"),
        ),
        Stage(
            "merge",
            dims.q_heads_of(world) * rows,
            merge,
            reads=("part", "lse", "pflag", "gate"),
            writes=("z",),
        ),
    )


# Weight-streaming stages that a plan may place before attention on some of
# its CTAs (which ones is read from the plan: _late_splits). Those CTAs start
# their attention tasks later by the stage's time, and the merge waits for
# the last split.
LATE_STAGES = ("gate", "gatec")
# Pages a split on such a CTA takes fewer than the others: the start delay
# over a page's time, both measured. Delay: per-CTA traces of a TP4 131k
# full layer (hand-off launch, gate on CTAs 192 .. 255) put those CTAs'
# attention starts 6.5-9 us after the others' (gate ~7.5 us at 16 rows,
# gatec ~6.5 us at 8). Page time: ~0.41 us in one pass (8 rows), ~0.58 us in
# two (16), FP8 cache, from 65k -> 131k single-GPU timings of this loop.
# Re-measure both when the gate's placement or size, or this loop, changes;
# too few pages shed leaves the late splits last, too many the early ones.
LATE_PAGES_ONE_PASS = gl.constexpr(16)
LATE_PAGES_TWO_PASSES = gl.constexpr(13)
# One pass, when the late CTAs are the grid's last (_late_block): TP8's
# gatec (32 tasks of 256 KiB) delays its CTAs' attention ~2.3 us, at ~0.28 us
# a page (per-CTA traces of a TP8 131k full layer, 8 rows, FP8 cache).
LATE_PAGES_LAST_ONE_PASS_TP4 = gl.constexpr(16)
LATE_PAGES_LAST_ONE_PASS_TP8 = gl.constexpr(8)


@gluon.constexpr_function
def _late_ctas(p) -> set[int]:
    """CTAs of plan ``p`` that run a ``LATE_STAGES`` stage before attn."""
    names = [st.name for st in p.stages]
    late = set()
    for st in p.stages[: names.index("attn")]:
        if st.name in LATE_STAGES:
            late.update(p.stage_ctas(st.name))
    return late


@gluon.constexpr_function
def _late_block(plan, SPLITS):
    """The late splits' block of a request's attention tasks, when the late
    CTAs hold exactly the last ``n / kv`` splits of every KV head: the
    request's last ``n`` tasks (``n`` late CTAs, a multiple of ``kv``) under
    blocks of ``n / kv`` splits. 0 otherwise (several requests or grid
    rounds, or late CTAs elsewhere)."""
    p = plan.plan
    attn = p.stages[[st.name for st in p.stages].index("attn")]
    kv = dims.kv_heads_of(p.world)
    late = _late_ctas(p)
    n = len(late)
    tasks = kv * int(SPLITS)
    if attn.tasks != tasks or attn.tasks > p.grid or n == 0 or n % kv:
        return 0
    if int(SPLITS) % (n // kv):
        return 0
    if late != {p.stage_cta("attn", t) for t in range(tasks - n, tasks)}:
        return 0
    return n // kv


@gluon.constexpr_function
def split_block(plan, SPLITS):
    """Consecutive splits of one KV head a request's attention tasks take
    before the next head's (:func:`_split_of_py`): the late block when the
    late CTAs are the request's last tasks (:func:`_late_block`), else
    ``SPLITS / kv``."""
    b = _late_block(plan, SPLITS)
    return b if b else int(SPLITS) // dims.kv_heads_of(plan.plan.world)


@gluon.constexpr_function
def late_pages_one_pass(plan, SPLITS):
    """Pages a late split sheds in one pass: :data:`LATE_PAGES_LAST_ONE_PASS_TP4` or
    ``_TP8`` when the late CTAs are the grid's last, else
    :data:`LATE_PAGES_ONE_PASS`."""
    if _late_block(plan, SPLITS):
        if plan.plan.world == 8:
            return int(LATE_PAGES_LAST_ONE_PASS_TP8)
        return int(LATE_PAGES_LAST_ONE_PASS_TP4)
    return int(LATE_PAGES_ONE_PASS)


@gluon.constexpr_function
def plan_splits(plan):
    """A request's attention splits in layer plan ``plan`` (its key): the
    attn tasks over the requests' KV heads. Kernels take the count from the
    plan, so a launch cannot pass one the plan was not built with."""
    requests = schedule.rows(plan) // plan.plan.chain
    kv_heads = dims.kv_heads_of(schedule.world(plan))
    return schedule.stage_tasks(plan, "attn") // (requests * kv_heads)


@gluon.constexpr_function
def _split_of_py(u, b, kv):
    """Split of a request's attention task ``u`` of ``kv`` KV heads: the
    tasks take blocks of ``b`` (:func:`split_block`) consecutive splits of
    one head, the heads in turn, so each ``b * kv`` tasks (CTAs) hold the
    same ``b`` splits of every head."""
    return u // (b * kv) * b + u % b


@gluon.constexpr_function
def _late_splits(plan, SPLITS):
    """How many of a request's last splits run on CTAs that first run a
    ``LATE_STAGES`` stage (task ``u`` of a request runs split
    ``_split_of(u)``); 0 when the attention tasks take more than one round
    of the grid."""
    p = plan.plan
    attn = p.stages[[st.name for st in p.stages].index("attn")]
    if attn.tasks > p.grid:
        return 0
    late = _late_ctas(p)
    kv = dims.kv_heads_of(p.world)
    b = split_block(plan, SPLITS)
    first = int(SPLITS)
    for t in range(attn.tasks):
        if p.stage_cta("attn", t) in late:
            first = min(first, _split_of_py(t % (kv * int(SPLITS)), b, kv))
    return int(SPLITS) - first


@gluon.constexpr_function
def _log2(n):
    n = int(n)
    return n.bit_length() - 1


@gluon.constexpr_function
def _mma(QM, N, nw):
    """WMMA layout of a ``[QM, N]`` result over ``nw`` waves: the waves take
    16-row tiles first, then 16-column tiles; waves past both repeat the
    work (a zero base)."""
    bases = []
    for i in range(min(_log2(QM // 16), _log2(nw))):
        bases.append([1 << i, 0])
    for j in range(min(_log2(N // 16), _log2(nw) - len(bases))):
        bases.append([0, 1 << j])
    while len(bases) < _log2(nw):
        bases.append([0, 0])
    return gl.amd.AMDWMMALayout(
        3, transposed=True, warp_bases=bases, instr_shape=[16, 16, 32]
    )


@gluon.constexpr_function
def _k_smem(bits):
    return gl.PaddedSharedLayout.with_identity_for(
        [[int(HEAD), 128 // int(bits)]], [int(PAGE), int(HEAD)], [1, 0]
    )


@gluon.constexpr_function
def _v_smem():
    return gl.PaddedSharedLayout.with_identity_for(
        [[int(HEAD), 16]], [int(PAGE), int(HEAD)], [1, 0]
    )


@gluon.constexpr_function
def _pair_layout(rank, nw, parts):
    """Index layouts of fetches of projection pairs: the last axis (K part
    ``e // 2``, value ``e % 2`` of the pair) in one thread, a head's 32
    pairs over a wave's lanes. ``rank`` 2: ``[32 pairs, 2 parts]``; 3:
    ``[rows, 32 pairs, 2 parts]``."""
    if rank == 2:
        return gl.BlockedLayout([1, 2 * parts], [32, 1], [nw, 1], [1, 0])
    return gl.BlockedLayout([1, 1, 2 * parts], [1, 32, 1], [nw, 1, 1], [2, 1, 0])


@gluon.constexpr_function
def _tree(mask):
    """Whether ``mask`` is a tree verify's ancestor-mask tensor, not the
    chain's ``None`` (plain or constexpr)."""
    return not (mask is None or (isinstance(mask, gl.constexpr) and mask.value is None))


@gluon.jit
def _depth(seq_len, base, tok, L0, TREE: gl.constexpr):
    """Token offsets past ``L0`` of the request rows ``tok`` (rows from
    ``base``): the rows themselves for a chain, their depths for a tree
    (``seq_len`` of a tree row is its position plus one)."""
    if TREE:
        return gl.load(seq_len + base + tok) - 1 - L0
    else:
        return tok


@gluon.jit
def _sees(tree_mask, base, qi_tok, kj, TREE: gl.constexpr):
    """Which of the launch's tokens ``kj`` the WMMA rows of tokens ``qi_tok``
    attend: ``u <= t`` for a chain; for a tree, the tokens of the row's
    ancestor-or-self mask (int64; a request has at most 16 rows, so the low
    32 bits hold it, and tokens past 31 are past C, masked by the caller)."""
    if TREE:
        anc = gl.load(tree_mask + base + qi_tok).to(gl.int32)
        return ((anc[:, None] >> gl.minimum(kj, 31)[None, :]) & 1) != 0
    else:
        return kj[None, :] <= qi_tok[:, None]


@gluon.jit
def _pair_index(pair, e, N: gl.constexpr, row0):
    """Partial-sum indices of values ``row0 + 2 pair`` and ``+ 1`` of a
    projection region of ``N`` values a K quarter (``e``: the last axis)."""
    return (e // 2) * N + row0 + 2 * pair + e % 2


@gluon.jit
def _quarters(x, e, parity: gl.constexpr, AX: gl.constexpr):
    """The sum of value ``parity``'s K parts (four from the qkvg stage,
    eight from the previous launch's qnext) in part order."""
    P: gl.constexpr = x.shape[AX] // 2
    s = gl.sum(gl.where(e == parity, x, 0.0), axis=AX)
    for q in gl.static_range(1, P):
        s = s + gl.sum(gl.where(e == 2 * q + parity, x, 0.0), axis=AX)
    return s


@gluon.jit
def _pair_values(got, e, AX: gl.constexpr):
    """(even, odd) BF16-rounded values (FP32) from the polled partial sums
    of :func:`_pair_index` (``e``: their last axis ``AX``)."""
    x = got.to(gl.float32, bitcast=True)
    lo = _quarters(x, e, 0, AX)
    hi = _quarters(x, e, 1, AX)
    return lo.to(gl.bfloat16).to(gl.float32), hi.to(gl.bfloat16).to(gl.float32)


@gluon.jit
def _norm_rope_rows(got, e, gain, rope, tok, pair, ROPE: gl.constexpr):
    """Per-head RMS norm (times ``gain``) and RoPE of polled projection rows
    ``[rows, 32 pairs, 8]`` (:func:`_pair_index`) whose token is ``tok``
    rows past ``rope``'s position: the (even, odd) FP32 values."""
    lo, hi = _pair_values(got, e, 2)
    inv = gl.rsqrt(gl.sum(lo * lo + hi * hi, axis=1) / HEAD + EPS)[:, None]
    lo = lo * inv * gain
    hi = hi * inv * gain
    if ROPE:
        c = gl.load(rope + tok * HEAD + pair)
        s = gl.load(rope + tok * HEAD + HEAD // 2 + pair)
        lo, hi = gl.fma(lo, c, -(hi * s)), gl.fma(hi, c, lo * s)
    return lo, hi


@gluon.constexpr_function
def _parts(proj):
    """K parts a fetched projection value holds: the qkvg stage's 4, or
    one, the previous launch's qnext's 8 parts summed as they load
    (``proj``)."""
    return 1 if proj else int(KSPLIT)


@gluon.jit
def _fetch(mb, proj_in, PROJ: gl.constexpr, rows, indices):
    """The projection words of a tuple of (at most four) index tensors
    ``indices`` (a value's part words, :func:`_pair_index`) of token rows
    ``rows`` (a tuple alike): polled from the qkvg region, or with ``PROJ``
    loaded from ``proj_in`` (int32 ``[rows, proj_words]``, which the
    previous launch stored), its eight K parts added in part order as
    :func:`_quarters` adds them (one part a value: holding all eight spilled
    VGPRs at 8 rows)."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    GATE_ROW: gl.constexpr = dims.gate_row(WORLD)
    PROJ_WORDS: gl.constexpr = proj_words(WORLD)
    out = ()
    if PROJ:
        for k in gl.static_range(len(indices)):
            at = proj_in + rows[k] * PROJ_WORDS + indices[k]
            s = gl.load(at).to(gl.float32, bitcast=True)
            for p in gl.static_range(1, NEXT_KSPLIT):
                s = s + gl.load(at + p * GATE_ROW).to(gl.float32, bitcast=True)
            out += (s.to(gl.int32, bitcast=True),)
    else:
        regions: gl.constexpr = ("qkvg",) * len(indices)
        at = ()
        for k in gl.static_range(len(indices)):
            at += (mb.row_offset(rows[k]) + indices[k],)
        out = mb.poll_many(regions, at)
    return out


@gluon.jit
def head_stage(
    mb,
    task,
    seq_len,
    slot,
    k_cache,
    v_cache,
    cos_sin,
    proj_in,
    ROPE: gl.constexpr,
    PROJ: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Head task ``task``: k head ``task % kv_heads`` of row ``task //
    kv_heads`` to the KV
    cache, and the head's 8 q heads of the row, RMS-normed (gain ``Q_GAIN``)
    and rotated, to the ``qn`` region as BF16 pairs for the attn tasks.

    Args:
        seq_len: int32 ``[rows]``: ``L + 1`` for the row's token at position
            ``L``.
        slot: int32 or int64 ``[rows]``: KV cache slot of the row's token.
        k_cache, v_cache: BF16 or FP8 e4m3 (unit scale) ``[slots,
            kv_heads, 64]``.
        cos_sin: FP32 ``[positions, 64]``: ``cos`` of the 32 pairs, then ``sin``
            (unused when ``ROPE`` is false).
        proj_in, PROJ: With ``PROJ`` the projection comes from ``proj_in``
            (:func:`_fetch`), else from the qkvg stage.
    """
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    WORLD: gl.constexpr = schedule.world(mb.plan)
    KV_STRIDE: gl.constexpr = dims.kv_width(WORLD)  # cache elements a slot
    GATE_ROW: gl.constexpr = dims.gate_row(WORLD)
    K_ROW: gl.constexpr = dims.k_row(WORLD)
    V_ROW: gl.constexpr = dims.v_row(WORLD)
    mb.stamp(STAGE, trace.START)
    row, g, _ = schedule.row_task(mb.plan, task, dims.kv_heads(WORLD))
    pl: gl.constexpr = _pair_layout(2, gl.num_warps(), _parts(PROJ))
    j = gl.arange(0, HEAD // 2, gl.SliceLayout(1, pl))
    e = gl.arange(0, 2 * _parts(PROJ), gl.SliceLayout(0, pl))[None, :]
    pos = gl.load(seq_len + row) - 1
    at = gl.load(slot + row).to(gl.int64) * KV_STRIDE + g * HEAD + 2 * j
    if ROPE:
        # The RoPE row loads before the poll; its offset grows with the
        # position: int64.
        rope = cos_sin + pos.to(gl.int64) * HEAD
        c = gl.load(rope + j)
        s = gl.load(rope + HEAD // 2 + j)
    # The 8 q heads of KV head g come in the same round trip: the head
    # stage norms and rotates them once for the row (qn), where each of the
    # KV head's attn tasks did it again in two to four more round trips.
    q3: gl.constexpr = _pair_layout(3, gl.num_warps(), _parts(PROJ))
    q2: gl.constexpr = gl.SliceLayout(2, q3)
    hq = gl.arange(0, GROUP, gl.SliceLayout(1, q2))[:, None]
    qj = gl.arange(0, HEAD // 2, gl.SliceLayout(0, q2))[None, :]
    qe = gl.arange(0, 2 * _parts(PROJ), gl.SliceLayout(0, gl.SliceLayout(1, q3)))[
        None, None, :
    ]
    q_at = _pair_index(
        qj[:, :, None], qe, GATE_ROW, ((g * GROUP + hq) * HEAD)[:, :, None]
    )
    kw, vw, qw = _fetch(
        mb,
        proj_in,
        PROJ,
        (row, row, row),
        (
            _pair_index(j[:, None], e, GATE_ROW, K_ROW + g * HEAD),
            _pair_index(j[:, None], e, GATE_ROW, V_ROW + g * HEAD),
            q_at,
        ),
    )
    mb.stamp(STAGE, trace.READY)
    q_lo, q_hi = _norm_rope_rows(
        qw, qe, Q_GAIN, cos_sin + pos.to(gl.int64) * HEAD, 0, qj, ROPE
    )
    mb.put(
        "qn",
        mb.row_offset(row) + (g * GROUP + hq) * (HEAD // 2) + qj,
        _bf16_word(q_lo, q_hi),
    )
    lo, hi = _pair_values(kw, e, 1)
    inv = gl.rsqrt(gl.sum(lo * lo + hi * hi, axis=0) / HEAD + EPS)
    lo = lo * inv
    hi = hi * inv
    if ROPE:
        lo, hi = gl.fma(lo, c, -(hi * s)), gl.fma(hi, c, lo * s)
    # The cache keeps the rotated k and the raw v, each rounded once; the
    # attn tasks take the same values (exact in BF16) from kvn.
    k_lo = lo.to(kv_dtype)
    k_hi = hi.to(kv_dtype)
    gl.store(k_cache + at, k_lo)
    gl.store(k_cache + at + 1, k_hi)
    vlo, vhi = _pair_values(vw, e, 1)
    v_lo = vlo.to(kv_dtype)
    v_hi = vhi.to(kv_dtype)
    gl.store(v_cache + at, v_lo)
    gl.store(v_cache + at + 1, v_hi)
    kv_at = mb.row_offset(row) + g * HEAD + j
    mb.put("kvn", kv_at, _bf16_word(k_lo.to(gl.float32), k_hi.to(gl.float32)))
    mb.put(
        "kvn",
        kv_at + HEAD // 2,
        _bf16_word(v_lo.to(gl.float32), v_hi.to(gl.float32)),
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _issue_page(
    KV_STRIDE: gl.constexpr,
    CACHE: gl.constexpr,
    k_cache,
    v_cache,
    table,
    page,
    last,
    g,
    k_slot,
    v_slot,
):
    """Start loading logical page ``page``'s K and V tiles of KV head ``g``.
    A page past ``last`` loads ``last`` again, so that every step issues the
    same two loads and waits for the same count (its keys are masked).
    ``KV_STRIDE``: cache elements a slot (its KV heads)."""
    _issue_physical(
        KV_STRIDE,
        CACHE,
        k_cache,
        v_cache,
        _physical(table, page, last),
        g,
        k_slot,
        v_slot,
    )


@gluon.jit
def _physical(table, page, last):
    """Physical page of logical page ``page`` (``last``'s past it)."""
    return gl.load(table + gl.minimum(page, last)).to(gl.int64)


@gluon.jit
def _physical_issue(table, page, last):
    """Start a scalar load of logical page ``page``'s table entry (as
    :func:`_physical`); the result is valid only after
    :func:`_physical_wait`. The launch never writes ``table``, so the scalar
    cache cannot hold a stale entry (the dispatch invalidates it)."""
    return gl.inline_asm(
        "s_load_b32 $0, $1, 0x0",
        "=s,s",
        [table + gl.minimum(page, last)],
        gl.int32,
        is_pure=False,
    )


@gluon.jit
def _physical_wait(entry):
    """The table entry :func:`_physical_issue` loaded, as an int64 page."""
    return gl.inline_asm(
        "s_wait_kmcnt 0x0", "=s,0", [entry], gl.int32, is_pure=False
    ).to(gl.int64)


@gluon.jit
def _issue_physical(
    KV_STRIDE: gl.constexpr,
    CACHE: gl.constexpr,
    k_cache,
    v_cache,
    physical,
    g,
    k_slot,
    v_slot,
):
    """Start loading physical page ``physical``'s K and V tiles of KV head
    ``g``."""
    at = physical * (PAGE * KV_STRIDE) + g * HEAD
    _issue_tile(KV_STRIDE, CACHE, k_cache + at, k_slot)
    _issue_tile(KV_STRIDE, CACHE, v_cache + at, v_slot)


@gluon.jit
def _issue_tile(KV_STRIDE: gl.constexpr, CACHE: gl.constexpr, base, buf):
    """Start loading the ``[64, 64]`` tile of one KV head's page at ``base``
    (``KV_STRIDE`` apart a key) into ``buf``, with load cache policy ``CACHE``
    (see KV_CACHE)."""
    desc = tdm.make_tensor_descriptor(
        base=base,
        shape=(PAGE, HEAD),
        strides=(KV_STRIDE, 1),
        block_shape=(PAGE, HEAD),
        layout=buf.type.layout,
    )
    tdm.async_load(desc, [0, 0], buf, cache_modifier=CACHE)


@gluon.jit
def _softmax_step(q, keys, values, valid, m, l, acc):
    """One page of the online base-2 softmax: BF16 ``keys [64, 64]`` (the
    K operand, transposed) and ``values [64, 64]`` (the V operand), where
    ``valid [QM, 64]``. ``m`` and ``l`` are in the scores' row layout."""
    qk_mma: gl.constexpr = valid.type.layout
    pv_mma: gl.constexpr = acc.type.layout
    scores = cdna5.wmma(q, keys, gl.zeros([q.shape[0], PAGE], gl.float32, qk_mma))
    scores = gl.where(valid, scores * QK_SCALE, float("-inf"))
    m_new = gl.maximum(m, gl.max(scores, axis=1))
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m - m_safe)
    p = gl.exp2(scores - m_safe[:, None])
    l = l * alpha + gl.sum(p, axis=1)
    p_op: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 8)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, pv_mma))[:, None]
    acc = cdna5.wmma(gl.convert_layout(p.to(gl.bfloat16), p_op), values, acc)
    return m_new, l, acc


@gluon.jit
def _half_step(
    q, keys, values, valid, lp, acc, qk_mma: gl.constexpr, MASK: gl.constexpr
):
    """:func:`_fixed_step` over half a page (``keys [64, 32]``, ``values
    [32, 64]``), in a ``qk_mma`` whose waves hold all of their rows' keys,
    so the weights reach p.v's operand inside the wave."""
    pv_mma: gl.constexpr = acc.type.layout
    scores = cdna5.wmma(
        q, keys, gl.zeros([q.shape[0], keys.shape[1]], gl.float32, qk_mma)
    )
    p = gl.exp2(scores * QK_SCALE)
    if MASK:
        p = gl.where(valid, p, 0.0)
    if len(lp.shape) == 2:
        lp = lp + p
    else:
        lp = lp + gl.sum(p, axis=1)
    p_op: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 8)
    acc = cdna5.wmma(gl.convert_layout(p.to(gl.bfloat16), p_op), values, acc)
    return lp, acc


@gluon.jit
def _fixed_step(
    q, keys, values, valid, lp, acc, qk_mma: gl.constexpr, MASK: gl.constexpr
):
    """One page of the fixed-reference softmax of ``attn_stage``:
    weights ``exp2(scores)`` (0 where not ``valid``, with ``MASK``; else
    every key is valid), their sum kept per element in ``lp`` (a
    ``[QP, PAGE]`` tile in ``qk_mma``) or per row (``[QP]``)."""
    pv_mma: gl.constexpr = acc.type.layout
    scores = cdna5.wmma(q, keys, gl.zeros([q.shape[0], PAGE], gl.float32, qk_mma))
    p = gl.exp2(scores * QK_SCALE)
    if MASK:
        p = gl.where(valid, p, 0.0)
    if len(lp.shape) == 2:
        lp = lp + p
    else:
        lp = lp + gl.sum(p, axis=1)
    p_op: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 8)
    acc = cdna5.wmma(gl.convert_layout(p.to(gl.bfloat16), p_op), values, acc)
    return lp, acc


@gluon.jit
def _store_pass(mb, acc, l, m, R0: gl.constexpr, base, s, g, C: gl.constexpr):
    """Publish one pass's WMMA rows ``R0 ..`` (a (row, head) each) of an attn
    task: FP32 ``acc / l`` to ``part`` and the LSE to ``lse``, as plain
    words (row r's copy starts at word ``2 row_offset(r)``)."""
    QP: gl.constexpr = acc.shape[0]
    pv_mma: gl.constexpr = acc.type.layout
    nw: gl.constexpr = gl.num_warps()
    l_acc = gl.convert_layout(l, gl.SliceLayout(1, pv_mma))
    out = acc / gl.where(l_acc > 0, l_acc, 1.0)[:, None]
    lse = gl.where(l > 0, m + gl.log2(gl.where(l > 0, l, 1.0)), float("-inf"))
    # The stores go out from a blocked layout: the WMMA layouts repeat
    # values over waves.
    ol: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [nw, 1], [1, 0])
    out = gl.convert_layout(out, ol)
    r = R0 + gl.arange(0, QP, gl.SliceLayout(1, ol))[:, None]
    c = gl.arange(0, HEAD, gl.SliceLayout(0, ol))[None, :]
    WORLD: gl.constexpr = schedule.world(mb.plan)
    KV_HEADS: gl.constexpr = dims.kv_heads(WORLD)
    Q_HEADS: gl.constexpr = dims.q_heads(WORLD)
    part = ((s * KV_HEADS + g) * GROUP + r % GROUP) * HEAD + c
    mb.store_words(
        "part",
        2 * mb.row_offset(base + gl.minimum(r // GROUP, C - 1)) + part,
        out,
        # (c >= 0) is always true: it broadcasts the row mask to the tile.
        mask=(r < C * GROUP) & (c >= 0),
    )
    ll: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    lse = gl.convert_layout(lse, ll)
    li = R0 + gl.arange(0, QP, ll)
    mb.store_words(
        "lse",
        2 * mb.row_offset(base + gl.minimum(li // GROUP, C - 1))
        + s * Q_HEADS
        + g * GROUP
        + li % GROUP,
        lse,
        mask=li < C * GROUP,
    )


@gluon.jit
def attn_stage(
    mb,
    task,
    seq_len,
    table,
    table_stride,
    k_cache,
    v_cache,
    cos_sin,
    proj_in,
    ROPE: gl.constexpr,
    PROJ: gl.constexpr,
    SPLITS: gl.constexpr,
    LAYER_WINDOW: gl.constexpr,
    STAGE: gl.constexpr,
    tree_mask=None,
):
    """Attn task ``task`` = (request ``task // (kv_heads SPLITS)``, KV head, split)
    of every row of the request.

    Args:
        seq_len: int32 ``[rows]``, as head_stage takes it (the request's
            first row's is read).
        table: int32 page tables of the requests, one row each (``PAGE``
            tokens a page), ``table_stride`` apart.
        cos_sin, ROPE, proj_in, PROJ: As head_stage takes them.
        LAYER_WINDOW: Attended positions of a sliding layer (``WINDOW``), 0 on
            a full layer.
        tree_mask: None (the request's rows are a chain), or int64
            ``[rows]``: each row's ancestor-or-self bitmask over its
            request's rows (a tree verify; ``seq_len`` then holds each row's
            position plus one, the root's first).
    """
    TREE: gl.constexpr = _tree(tree_mask)
    C: gl.constexpr = schedule.chain(mb.plan)
    gl.static_assert(C <= 16, "a request's rows are one WMMA tile of 128 rows")
    # One WMMA row per (row, q head): rows past C * GROUP are zero.
    QM: gl.constexpr = max(16, triton.next_power_of_2(C * GROUP))
    # Past 64 WMMA rows (a request of more than 8 tokens) the softmax runs in
    # passes of 64 rows over each page: a [128, 64] tile spreads the waves
    # over rows only, so each wave would hold the whole page's K and V
    # operands (128 VGPRs), which spilled. A pass of 64 rows is the 8-token
    # tile, and every pass reuses one load of the page's operands.
    QP: gl.constexpr = min(QM, 64)
    PASSES: gl.constexpr = QM // QP
    gl.static_assert(PASSES <= 2, "at most two passes of 64 rows")
    nw: gl.constexpr = gl.num_warps()
    # A full layer's one pass at 5-8 rows (the row tiles on half the
    # waves, the page's two 32-key halves on the other half) pipelines its
    # pages by one (see below) and keeps one page more in the ring, so as
    # many loads stay in flight past the page it computes on.
    PIPELINED: gl.constexpr = (
        (PASSES == 1) & (LAYER_WINDOW == 0) & (nw == 2 * (QP // 16))
    )
    DEPTH: gl.constexpr = FULL_NBUF if LAYER_WINDOW == 0 else NBUF
    RING: gl.constexpr = DEPTH + 1 if PIPELINED else DEPTH
    # A window can start on the last token of a page. Keep the refill
    # loop for two passes to limit register pressure.
    MAX_PAGES: gl.constexpr = (LAYER_WINDOW + PAGE - 2) // PAGE + 1
    FITS: gl.constexpr = MAX_PAGES <= SPLITS * (RING - 1)
    RESIDENT: gl.constexpr = (LAYER_WINDOW > 0) & (PASSES == 1) & FITS
    qk_mma: gl.constexpr = _mma(QP, PAGE, nw)
    pv_mma: gl.constexpr = _mma(QP, HEAD, nw)
    q_op: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)
    k_op: gl.constexpr = gl.DotOperandLayout(1, qk_mma, 8)
    v_op: gl.constexpr = gl.DotOperandLayout(1, pv_mma, 8)
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    # Full layers read the cache once a step: non-temporal; a sliding
    # window is read again next step (see KV_CACHE).
    KVC: gl.constexpr = KV_CACHE if LAYER_WINDOW == 0 else ""
    mb.stamp(STAGE, trace.START)
    # A request's tasks interleave its KV heads in blocks (_split_of_py), so
    # CTAs that start late (_late_splits) hold the same few splits of every
    # head rather than all of one head's.
    WORLD: gl.constexpr = schedule.world(mb.plan)
    KV_HEADS: gl.constexpr = dims.kv_heads(WORLD)
    KV_STRIDE: gl.constexpr = dims.kv_width(WORLD)  # cache elements a slot
    BLOCK: gl.constexpr = split_block(mb.plan, SPLITS)
    req = task // (KV_HEADS * SPLITS)
    u = task % (KV_HEADS * SPLITS)
    g = u // BLOCK % KV_HEADS
    s = u // (BLOCK * KV_HEADS) * BLOCK + u % BLOCK
    base = req * C
    table = table + req.to(gl.int64) * table_stride

    L0 = gl.load(seq_len + base) - 1
    # The cached keys of the splits: from row 0's first key, before L0, in
    # whole pages a split.
    if LAYER_WINDOW == 0:
        first = 0
    else:
        first = gl.maximum(L0 - LAYER_WINDOW + 1, 0)
    page_lo = first // PAGE
    page_hi = (L0 + PAGE - 1) // PAGE
    LATE: gl.constexpr = _late_splits(mb.plan, SPLITS) if LAYER_WINDOW == 0 else 0
    if LATE == 0:
        per = (page_hi - page_lo + SPLITS - 1) // SPLITS
        p0 = page_lo + s * per
        p1 = gl.minimum(p0 + per, page_hi)
    else:
        # The last LATE splits start late (a weight stream before them on
        # their CTAs) and take SHED pages fewer than the others: early
        # splits E pages each, late ones E - SHED (at least 0), which still
        # cover every page.
        SHED: gl.constexpr = (
            LATE_PAGES_TWO_PASSES
            if PASSES == 2
            else late_pages_one_pass(mb.plan, SPLITS)
        )
        EARLY: gl.constexpr = SPLITS - LATE
        E = (page_hi - page_lo + LATE * SHED + SPLITS - 1) // SPLITS
        Lt = gl.maximum(E - SHED, 0)
        p0 = page_lo + gl.where(s < EARLY, s * E, EARLY * E + (s - EARLY) * Lt)
        p1 = gl.minimum(p0 + gl.where(s < EARLY, E, Lt), page_hi)
    last = gl.maximum(page_hi - 1, 0)

    # The first pages load before the poll: they do not depend on this
    # launch, and they arrive while the projections run.
    k_ring = gl.allocate_shared_memory(
        kv_dtype, [RING, PAGE, HEAD], _k_smem(kv_dtype.primitive_bitwidth)
    )
    v_ring = gl.allocate_shared_memory(kv_dtype, [RING, PAGE, HEAD], _v_smem())
    for i in gl.static_range(RING - 1):
        if not RESIDENT or p0 + i < p1:
            _issue_page(
                KV_STRIDE,
                KVC,
                k_cache,
                v_cache,
                table,
                p0 + i,
                last,
                g,
                k_ring.index(i),
                v_ring.index(i),
            )

    # The launch's k and v (16 rows: rows past C repeat C - 1) as the cache
    # holds them, and q of the 8 heads of every row, normed and rotated:
    # head_stage's kvn and qn, BF16 pairs, in one round trip. A thread
    # holds one pair word, a wave's 32 lanes a head.
    KT: gl.constexpr = 16
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [QM, HEAD], plain)
    # The launch's k and v as the cache holds them: rounded once to its
    # dtype, in the first KT rows of a page-sized tile whose other rows are
    # zero (their scores are masked; zero values keep 0 * NaN out). The
    # zero rows are stored before the poll; no wave stores them again.
    cur_k = gl.allocate_shared_memory(gl.bfloat16, [PAGE, HEAD], plain)
    cur_v = gl.allocate_shared_memory(gl.bfloat16, [PAGE, HEAD], plain)
    zl: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [nw, 1], [1, 0])
    # Rows KT .. PAGE - 1 in two power-of-two slices.
    gl.static_assert(PAGE == 4 * KT, "zero rows: one KT slice, then two")
    cur_k.slice(KT, KT).store(gl.zeros([KT, HEAD], gl.bfloat16, zl))
    cur_v.slice(KT, KT).store(gl.zeros([KT, HEAD], gl.bfloat16, zl))
    cur_k.slice(2 * KT, 2 * KT).store(gl.zeros([2 * KT, HEAD], gl.bfloat16, zl))
    cur_v.slice(2 * KT, 2 * KT).store(gl.zeros([2 * KT, HEAD], gl.bfloat16, zl))
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    wj = gl.arange(0, HEAD // 2, gl.SliceLayout(0, wl))[None, :]
    k_tok = gl.minimum(gl.arange(0, KT, gl.SliceLayout(1, wl))[:, None], C - 1)
    k_at = mb.row_offset(base + k_tok) + g * HEAD + wj
    qr = gl.arange(0, QM, gl.SliceLayout(1, wl))[:, None]
    q_tok = gl.minimum(qr // GROUP, C - 1)
    q_at = mb.row_offset(base + q_tok) + (g * GROUP + qr % GROUP) * (HEAD // 2) + wj
    got_k, got_v, got_q = mb.poll_many(
        ("kvn", "kvn", "qn"), (k_at, k_at + HEAD // 2, q_at)
    )
    mb.stamp(STAGE, trace.READY)
    cur_k.slice(0, KT).store(_bf16_pairs(got_k, KT))
    cur_v.slice(0, KT).store(_bf16_pairs(got_v, KT))
    q_all = _bf16_pairs(got_q, QM)
    q_rows = gl.arange(0, QM, gl.SliceLayout(1, q_all.type.layout))[:, None]
    q_smem.store(gl.where(q_rows < C * GROUP, q_all, 0.0))

    if RESIDENT:
        # All waves finish their tiles before the common Q barrier. Empty
        # splits issued nothing and still join it for the current tokens.
        tdm.async_wait(0)
    gl.barrier()
    q = q_smem.slice(0, QP).load(q_op)
    # Row t's first attended key (a sliding layer's window).
    qi = gl.arange(0, QP, gl.SliceLayout(1, qk_mma))
    qi_tok = gl.minimum(qi // GROUP, C - 1)
    if LAYER_WINDOW == 0:
        row_first = gl.zeros_like(qi_tok)
    else:
        row_first = L0 + _depth(seq_len, base, qi_tok, L0, TREE) - LAYER_WINDOW + 1
    acc = gl.zeros([QP, HEAD], gl.float32, pv_mma)
    if PASSES == 2:
        q1 = q_smem.slice(QP, QP).load(q_op)
        qi_tok1 = gl.minimum((QP + qi) // GROUP, C - 1)
        if LAYER_WINDOW == 0:
            row_first1 = gl.zeros_like(qi_tok1)
        else:
            row_first1 = (
                L0 + _depth(seq_len, base, qi_tok1, L0, TREE) - LAYER_WINDOW + 1
            )
        acc1 = gl.zeros([QP, HEAD], gl.float32, pv_mma)
    kj = gl.arange(0, PAGE, gl.SliceLayout(0, qk_mma))
    vj = gl.arange(0, PAGE, gl.SliceLayout(1, v_op))
    # The first key every row of the request sees: a row's window starts at
    # most C - 1 positions past row 0's (a tree row's depth is below C).
    if LAYER_WINDOW == 0:
        seen_by_all = 0
    else:
        seen_by_all = L0 + C - LAYER_WINDOW
    # Fixed-reference softmax (no running maximum): the weights are exp2 of
    # the scores themselves, and a row's weight sum stays a tile (lp) until
    # the loop ends, so a page has no cross-wave reduction (the running
    # maximum and sum were 4 of a page's ~7 exchanges through LDS, each
    # behind a barrier). Safe by the norms: q is RMS-normed with gain Q_GAIN
    # and k RMS-normed (gain 1), so |q.k| <= Q_GAIN * HEAD (times ~1.07 for
    # k's FP8 rounding), and a score (times QK_SCALE) lies within +-68 in
    # base 2: weights within 2^+-68, sums over 2^20 keys of values below 2^9
    # within 2^97, all normal FP32 (and BF16, which has FP32's exponent
    # range). Not bit-exact against the online softmax: a weight rounds to
    # BF16 relative to 1 rather than to the row's maximum.
    # Two passes (a 16-token request) keep row sums instead: two tiles
    # spilled.
    # A full layer's two passes (9 to 16 rows) take half-page steps whose
    # weights stay in the wave (see below). One pass keeps the full page with
    # the keys split over waves: its waves past the 4 row tiles would repeat
    # q.k. A sliding layer's window is too short to gain, and the half-page
    # code there grew the whole layer's high-VGPR switches.
    if (PASSES == 2) & (LAYER_WINDOW == 0):
        # Splits of many pages (a long context) run each pass as the
        # one-pass loop does: the page's two 32-key halves on two wave
        # groups, weights in the wave, and the groups' sums added once after
        # the loop; one load of each half serves both passes.
        # Not for a BF16 cache: its two passes spilled (16 rows, 512 VGPRs).
        if (
            (nw == 2 * (QP // 16))
            & (kv_dtype.primitive_bitwidth == 8)
            & (p1 - p0 >= BATCH_MIN_PAGES)
        ):
            HK2: gl.constexpr = PAGE // 2
            b2: gl.constexpr = [[0, 1, 0], [0, 2, 0], [1, 0, 0]]
            qk3b: gl.constexpr = gl.amd.AMDWMMALayout(
                3, transposed=True, warp_bases=b2, instr_shape=[16, 16, 32], rank=3
            )
            pv3b: gl.constexpr = gl.amd.AMDWMMALayout(
                3, transposed=True, warp_bases=b2, instr_shape=[16, 16, 32], rank=3
            )
            q_op3b: gl.constexpr = gl.DotOperandLayout(0, qk3b, 8)
            k_op3b: gl.constexpr = gl.DotOperandLayout(1, qk3b, 8)
            p_op3b: gl.constexpr = gl.DotOperandLayout(0, pv3b, 8)
            v_op3b: gl.constexpr = gl.DotOperandLayout(1, pv3b, 8)
            q_ha = gl.convert_layout(gl.join(q, q).permute([2, 0, 1]), q_op3b)
            q_hb = gl.convert_layout(gl.join(q1, q1).permute([2, 0, 1]), q_op3b)
            hb2 = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, qk3b)))
            kb2 = gl.arange(0, HK2, gl.SliceLayout(0, gl.SliceLayout(1, qk3b)))
            keyb = hb2[:, None, None] * HK2 + kb2[None, None, :]
            hv2 = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, v_op3b)))
            jv2 = gl.arange(0, HK2, gl.SliceLayout(0, gl.SliceLayout(2, v_op3b)))
            vkeyb = hv2[:, None, None] * HK2 + jv2[None, :, None]
            # Row sums, not weight tiles: two passes' tiles spilled.
            lpa = gl.zeros([2, QP], gl.float32, gl.SliceLayout(2, qk3b))
            lpb = gl.zeros([2, QP], gl.float32, gl.SliceLayout(2, qk3b))
            acca = gl.zeros([2, QP, HEAD], gl.float32, pv3b)
            accb = gl.zeros([2, QP, HEAD], gl.float32, pv3b)
            for page in range(p0, p1):
                b = (page - p0) % RING
                # Every wave is done with the slot the next load refills (the
                # page before this one's).
                gl.barrier()
                ahead = (b + RING - 1) % RING
                _issue_page(
                    KV_STRIDE,
                    KVC,
                    k_cache,
                    v_cache,
                    table,
                    page + RING - 1,
                    last,
                    g,
                    k_ring.index(ahead),
                    v_ring.index(ahead),
                )
                tdm.async_wait(2 * (RING - 1))
                gl.barrier()
                kh = (
                    k_ring.index(b)
                    .reshape([2, HK2, HEAD])
                    .permute([0, 2, 1])
                    .load(k_op3b)
                ).to(gl.bfloat16)
                vh = (
                    v_ring.index(b).reshape([2, HK2, HEAD]).load(v_op3b).to(gl.bfloat16)
                )
                pa = gl.exp2(
                    cdna5.wmma(q_ha, kh, gl.zeros([2, QP, HK2], gl.float32, qk3b))
                    * QK_SCALE
                )
                pb = gl.exp2(
                    cdna5.wmma(q_hb, kh, gl.zeros([2, QP, HK2], gl.float32, qk3b))
                    * QK_SCALE
                )
                if page * PAGE + PAGE > L0:
                    # Slots past L0 may hold anything, NaN included: their
                    # weights are 0, and 0 * NaN would poison the sum.
                    inb = page * PAGE + keyb < L0
                    pa = gl.where(inb, pa, 0.0)
                    pb = gl.where(inb, pb, 0.0)
                    vh = gl.where(page * PAGE + vkeyb < L0, vh, 0.0)
                lpa = lpa + gl.sum(pa, axis=2)
                lpb = lpb + gl.sum(pb, axis=2)
                acca = cdna5.wmma(
                    gl.convert_layout(pa.to(gl.bfloat16), p_op3b), vh, acca
                )
                accb = cdna5.wmma(
                    gl.convert_layout(pb.to(gl.bfloat16), p_op3b), vh, accb
                )
            tdm.async_wait(0)
            gl.barrier()
            lp = gl.convert_layout(
                gl.sum(lpa, axis=0), gl.SliceLayout(1, _mma(QP, 16, nw))
            )
            lp1 = gl.convert_layout(
                gl.sum(lpb, axis=0), gl.SliceLayout(1, _mma(QP, 16, nw))
            )
            redb: gl.constexpr = gl.amd.AMDWMMALayout(
                3,
                transposed=True,
                warp_bases=[[0, 1, 0], [0, 2, 0], [0, 0, 1]],
                reg_bases=[[1, 0, 0]],
                instr_shape=[16, 16, 32],
                rank=3,
            )
            accs = gl.allocate_shared_memory(
                gl.float32,
                [2, QP, HEAD],
                gl.PaddedSharedLayout.with_identity_for(
                    [[HEAD, 1]], [2, QP, HEAD], [2, 1, 0]
                ),
            )
            accs.store(acca)
            gl.barrier()
            acc = gl.convert_layout(gl.sum(accs.load(redb), axis=0), pv_mma)
            gl.barrier()
            accs.store(accb)
            gl.barrier()
            acc1 = gl.convert_layout(gl.sum(accs.load(redb), axis=0), pv_mma)
            # The launch's own tokens need q again: reloaded, so the loop does
            # not keep both passes' q live beside their batched copies.
            q = q_smem.slice(0, QP).load(q_op)
            q1 = q_smem.slice(QP, QP).load(q_op)
        else:
            # A page goes through q.k and p.v in two halves of HK keys, in a q.k
            # layout whose waves take 16-row tiles only and hold all of a half's
            # keys: a page's weights then reach p.v's operand inside the wave (with
            # the keys split over waves, every page's weights crossed the waves
            # through LDS), and a wave's K operand stays half a page.
            HK: gl.constexpr = PAGE // 2
            qkh: gl.constexpr = _mma(QP, 16, nw)
            k_oph: gl.constexpr = gl.DotOperandLayout(1, qkh, 8)
            qh = gl.convert_layout(q, gl.DotOperandLayout(0, qkh, 8))
            row_first_h = gl.convert_layout(row_first, gl.SliceLayout(1, qkh))
            kjh = gl.arange(0, HK, gl.SliceLayout(0, qkh))
            vjh = gl.arange(0, HK, gl.SliceLayout(1, v_op))
            if PASSES == 1:
                lp = gl.zeros([QP, HK], gl.float32, qkh)
                q1h = qh
                row_first1_h = row_first_h
            else:
                lp = gl.zeros([QP], gl.float32, gl.SliceLayout(1, qkh))
                lp1 = gl.zeros([QP], gl.float32, gl.SliceLayout(1, qkh))
                q1h = gl.convert_layout(q1, gl.DotOperandLayout(0, qkh, 8))
                row_first1_h = gl.convert_layout(row_first1, gl.SliceLayout(1, qkh))
            for page in range(p0, p1):
                b = (page - p0) % RING
                # Every wave is done with the slot the next load refills (the page
                # before this one's).
                gl.barrier()
                ahead = (b + RING - 1) % RING
                _issue_page(
                    KV_STRIDE,
                    KVC,
                    k_cache,
                    v_cache,
                    table,
                    page + RING - 1,
                    last,
                    g,
                    k_ring.index(ahead),
                    v_ring.index(ahead),
                )
                # This page's tiles are in once the later pages' loads are the only
                # ones in flight; another wave loaded part of each tile.
                tdm.async_wait(2 * (RING - 1))
                gl.barrier()
                for hh in gl.static_range(2):
                    keys = (
                        k_ring.index(b).slice(hh * HK, HK).permute([1, 0]).load(k_oph)
                    ).to(gl.bfloat16)
                    values = (
                        v_ring.index(b).slice(hh * HK, HK).load(v_op).to(gl.bfloat16)
                    )
                    if (page * PAGE + PAGE <= L0) & (page * PAGE >= seen_by_all):
                        # Every row sees every key of the page: no masks (most pages
                        # of a long context; the masks were about a third of a
                        # page's instructions).
                        lp, acc = _half_step(qh, keys, values, lp, lp, acc, qkh, False)
                        if PASSES == 2:
                            lp1, acc1 = _half_step(
                                q1h, keys, values, lp1, lp1, acc1, qkh, False
                            )
                    else:
                        js = page * PAGE + hh * HK + kjh
                        valid = (js[None, :] < L0) & (
                            js[None, :] >= row_first_h[:, None]
                        )
                        # Slots past L0 may hold anything, NaN included: their
                        # weights are 0, and 0 * NaN would poison the sum.
                        values = gl.where(
                            (page * PAGE + hh * HK + vjh < L0)[:, None], values, 0.0
                        )
                        lp, acc = _half_step(
                            qh, keys, values, valid, lp, acc, qkh, True
                        )
                        if PASSES == 2:
                            valid1 = (js[None, :] < L0) & (
                                js[None, :] >= row_first1_h[:, None]
                            )
                            lp1, acc1 = _half_step(
                                q1h, keys, values, valid1, lp1, acc1, qkh, True
                            )
    elif PIPELINED:
        # One pass (up to 8 rows) of a full layer: the row tiles take half
        # the waves, and the other half took the page's other 32 keys, so
        # every page's weights crossed the waves through LDS on their way to
        # p.v. Here the page is a batch of two 32-key halves, one per wave
        # group: q.k, the weights and p.v of a half stay in its waves (two
        # independent page chains per CU), and the groups' sums add once
        # after the loop.
        # A launch of few pages per split (a short context) keeps the
        # page-split loop: the halves' final sum costs ~1 us, more than
        # the batch saves over fewer than BATCH_MIN_PAGES pages.
        if p1 - p0 >= BATCH_MIN_PAGES:
            HK: gl.constexpr = PAGE // 2
            bases3: gl.constexpr = [[0, 1, 0], [0, 2, 0], [1, 0, 0]]
            qk3: gl.constexpr = gl.amd.AMDWMMALayout(
                3, transposed=True, warp_bases=bases3, instr_shape=[16, 16, 32], rank=3
            )
            pv3: gl.constexpr = gl.amd.AMDWMMALayout(
                3, transposed=True, warp_bases=bases3, instr_shape=[16, 16, 32], rank=3
            )
            q_op3: gl.constexpr = gl.DotOperandLayout(0, qk3, 8)
            k_op3: gl.constexpr = gl.DotOperandLayout(1, qk3, 8)
            p_op3: gl.constexpr = gl.DotOperandLayout(0, pv3, 8)
            v_op3: gl.constexpr = gl.DotOperandLayout(1, pv3, 8)
            q_halves = gl.convert_layout(gl.join(q, q).permute([2, 0, 1]), q_op3)
            hb = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, qk3)))
            kb = gl.arange(0, HK, gl.SliceLayout(0, gl.SliceLayout(1, qk3)))
            key3 = hb[:, None, None] * HK + kb[None, None, :]
            hv = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, v_op3)))
            jv = gl.arange(0, HK, gl.SliceLayout(0, gl.SliceLayout(2, v_op3)))
            vkey3 = hv[:, None, None] * HK + jv[None, :, None]
            lp3 = gl.zeros([2, QP, HK], gl.float32, qk3)
            acc3 = gl.zeros([2, QP, HEAD], gl.float32, pv3)
            # Software-pipelined by one page: a step's q.k is the next
            # page's, so its WMMAs overlap this page's exp2 and p.v (with
            # two waves a SIMD, one page's dependent chain left it idle).
            # The ring holds this page's V, the next page's K and V, and
            # the page loading after them.
            # Design 2 (FP8 KV): load next page's V with its K after the
            # pair-ready barrier, carry it in FP8 registers across QK, and
            # widen to BF16 only at the next step's PV. BF16 KV keeps the
            # uncarried schedule to avoid VGPR spills.
            CARRY_V_FP8: gl.constexpr = kv_dtype.primitive_bitwidth == 8
            tdm.async_wait(2 * (RING - 2))
            gl.barrier()
            keys0 = (
                k_ring.index(0)
                .reshape([2, HK, HEAD])
                .permute([0, 2, 1])
                .load(k_op3)
                .to(gl.bfloat16)
            )
            if CARRY_V_FP8:
                v_raw3 = v_ring.index(0).reshape([2, HK, HEAD]).load(v_op3)
            scores3 = cdna5.wmma(
                q_halves,
                keys0,
                gl.zeros([2, QP, HK], gl.float32, qk3),
            )
            physical = _physical_wait(_physical_issue(table, p0 + RING - 1, last))
            # Only the last page of the last split can extend past L0; peel
            # it out so the hot loop stays branch-free and mask-free.
            full_p1 = gl.maximum(p0, gl.minimum(p1, L0 // PAGE))
            for page in range(p0, full_p1):
                b = (page - p0) % RING
                # Every wave is done with the slot the next load refills (the
                # page before this one's).
                gl.barrier()
                ahead = (b + RING - 1) % RING
                _issue_physical(
                    KV_STRIDE,
                    KVC,
                    k_cache,
                    v_cache,
                    physical,
                    g,
                    k_ring.index(ahead),
                    v_ring.index(ahead),
                )
                # The next page's tiles are in once the pages after it are the
                # only loads in flight; another wave loaded part of each tile.
                # Past the split it is a repeat of the last page, whose scores
                # go unused.
                tdm.async_wait(2 * (RING - 2))
                gl.barrier()
                # A scalar load of the next page's table entry (avoids vector
                # load + v_readfirstlane stall and address-VGPR xcnt stall);
                # waited for at the end of the step.
                entry = _physical_issue(table, page + RING, last)
                if CARRY_V_FP8:
                    values3 = v_raw3.to(gl.bfloat16)
                else:
                    values3 = (
                        v_ring.index(b)
                        .reshape([2, HK, HEAD])
                        .load(v_op3)
                        .to(gl.bfloat16)
                    )
                p3 = gl.exp2(scores3 * QK_SCALE)
                lp3 = lp3 + p3
                acc3 = cdna5.wmma(
                    gl.convert_layout(p3.to(gl.bfloat16), p_op3), values3, acc3
                )
                next_b = (b + 1) % RING
                keys3 = (
                    k_ring.index(next_b)
                    .reshape([2, HK, HEAD])
                    .permute([0, 2, 1])
                    .load(k_op3)
                ).to(gl.bfloat16)
                if CARRY_V_FP8:
                    v_raw3 = v_ring.index(next_b).reshape([2, HK, HEAD]).load(v_op3)
                scores3 = cdna5.wmma(
                    q_halves, keys3, gl.zeros([2, QP, HK], gl.float32, qk3)
                )
                physical = _physical_wait(entry)
            if full_p1 < p1:
                # Peeled partial tail page (slots past L0 may hold anything,
                # NaN included: zero both weights and values).
                b = (full_p1 - p0) % RING
                tdm.async_wait(0)
                gl.barrier()
                if CARRY_V_FP8:
                    values3 = v_raw3.to(gl.bfloat16)
                else:
                    values3 = (
                        v_ring.index(b)
                        .reshape([2, HK, HEAD])
                        .load(v_op3)
                        .to(gl.bfloat16)
                    )
                p3 = gl.exp2(scores3 * QK_SCALE)
                p3 = gl.where(full_p1 * PAGE + key3 < L0, p3, 0.0)
                values3 = gl.where(full_p1 * PAGE + vkey3 < L0, values3, 0.0)
                lp3 = lp3 + p3
                acc3 = cdna5.wmma(
                    gl.convert_layout(p3.to(gl.bfloat16), p_op3), values3, acc3
                )
            # The cross-wave sums may use the ring's LDS as scratch.
            tdm.async_wait(0)
            gl.barrier()
            lp = gl.convert_layout(
                gl.sum(gl.sum(lp3, axis=2), axis=0), gl.SliceLayout(1, qk_mma)
            )[:, None]
            # The halves' p.v sums add through LDS in one store and one load
            # (the generic reduction across the wave groups took ~1.3 us): the
            # load's layout keeps the half index in registers and is p.v's
            # layout otherwise, so the add is in-thread.
            red: gl.constexpr = gl.amd.AMDWMMALayout(
                3,
                transposed=True,
                warp_bases=[[0, 1, 0], [0, 2, 0], [0, 0, 1]],
                reg_bases=[[1, 0, 0]],
                instr_shape=[16, 16, 32],
                rank=3,
            )
            acc_smem = gl.allocate_shared_memory(
                gl.float32,
                [2, QP, HEAD],
                gl.PaddedSharedLayout.with_identity_for(
                    [[HEAD, 1]], [2, QP, HEAD], [2, 1, 0]
                ),
            )
            acc_smem.store(acc3)
            gl.barrier()
            acc = gl.convert_layout(gl.sum(acc_smem.load(red), axis=0), pv_mma)
        else:
            if PASSES == 1:
                lp = gl.zeros([QP, PAGE], gl.float32, qk_mma)
            else:
                lp = gl.zeros([QP], gl.float32, gl.SliceLayout(1, qk_mma))
                lp1 = gl.zeros([QP], gl.float32, gl.SliceLayout(1, qk_mma))
            for page in range(p0, p1):
                b = (page - p0) % RING
                # Every wave is done with the slot the next load refills (the page
                # before this one's).
                gl.barrier()
                ahead = (b + RING - 1) % RING
                _issue_page(
                    KV_STRIDE,
                    KVC,
                    k_cache,
                    v_cache,
                    table,
                    page + RING - 1,
                    last,
                    g,
                    k_ring.index(ahead),
                    v_ring.index(ahead),
                )
                # This page's tiles are in once the later pages' loads are the only
                # ones in flight; another wave loaded part of each tile.
                tdm.async_wait(2 * (RING - 1))
                gl.barrier()
                keys = k_ring.index(b).permute([1, 0]).load(k_op).to(gl.bfloat16)
                values = v_ring.index(b).load(v_op).to(gl.bfloat16)
                if (page * PAGE + PAGE <= L0) & (page * PAGE >= seen_by_all):
                    # Every row sees every key of the page: no masks (most pages of
                    # a long context; the masks were about a third of a page's
                    # instructions).
                    lp, acc = _fixed_step(q, keys, values, lp, lp, acc, qk_mma, False)
                    if PASSES == 2:
                        lp1, acc1 = _fixed_step(
                            q1, keys, values, lp1, lp1, acc1, qk_mma, False
                        )
                else:
                    js = page * PAGE + kj
                    valid = (js[None, :] < L0) & (js[None, :] >= row_first[:, None])
                    # Slots past L0 may hold anything, NaN included: their weights
                    # are 0, and 0 * NaN would poison the sum.
                    values = gl.where((page * PAGE + vj < L0)[:, None], values, 0.0)
                    lp, acc = _fixed_step(q, keys, values, valid, lp, acc, qk_mma, True)
                    if PASSES == 2:
                        valid1 = (js[None, :] < L0) & (
                            js[None, :] >= row_first1[:, None]
                        )
                        lp1, acc1 = _fixed_step(
                            q1, keys, values, valid1, lp1, acc1, qk_mma, True
                        )
            tdm.async_wait(0)
            gl.barrier()
            lp = gl.sum(lp, axis=1)[:, None]
    else:
        if PASSES == 1:
            lp = gl.zeros([QP, PAGE], gl.float32, qk_mma)
        else:
            lp = gl.zeros([QP], gl.float32, gl.SliceLayout(1, qk_mma))
            lp1 = gl.zeros([QP], gl.float32, gl.SliceLayout(1, qk_mma))
        for page in range(p0, p1):
            if RESIDENT:
                b = page - p0
            else:
                b = (page - p0) % RING
                # Every wave is done with the slot the next load refills (the page
                # before this one's).
                gl.barrier()
                ahead = (b + RING - 1) % RING
                _issue_page(
                    KV_STRIDE,
                    KVC,
                    k_cache,
                    v_cache,
                    table,
                    page + RING - 1,
                    last,
                    g,
                    k_ring.index(ahead),
                    v_ring.index(ahead),
                )
                # This page's tiles are in once the later pages' loads are the only
                # ones in flight; another wave loaded part of each tile.
                tdm.async_wait(2 * (RING - 1))
                gl.barrier()
            keys = k_ring.index(b).permute([1, 0]).load(k_op).to(gl.bfloat16)
            values = v_ring.index(b).load(v_op).to(gl.bfloat16)
            if (page * PAGE + PAGE <= L0) & (page * PAGE >= seen_by_all):
                # Every row sees every key of the page: no masks (most pages of
                # a long context; the masks were about a third of a page's
                # instructions).
                lp, acc = _fixed_step(q, keys, values, lp, lp, acc, qk_mma, False)
                if PASSES == 2:
                    lp1, acc1 = _fixed_step(
                        q1, keys, values, lp1, lp1, acc1, qk_mma, False
                    )
            else:
                js = page * PAGE + kj
                valid = (js[None, :] < L0) & (js[None, :] >= row_first[:, None])
                # Slots past L0 may hold anything, NaN included: their weights
                # are 0, and 0 * NaN would poison the sum.
                values = gl.where((page * PAGE + vj < L0)[:, None], values, 0.0)
                lp, acc = _fixed_step(q, keys, values, valid, lp, acc, qk_mma, True)
                if PASSES == 2:
                    valid1 = (js[None, :] < L0) & (js[None, :] >= row_first1[:, None])
                    lp1, acc1 = _fixed_step(
                        q1, keys, values, valid1, lp1, acc1, qk_mma, True
                    )
    # No load may still write LDS when the launch moves on (nor when the
    # weight sums reduce across the waves: their scratch may be the ring's,
    # and another wave loaded part of each tile).
    if not RESIDENT:
        tdm.async_wait(0)
    gl.barrier()
    # The fixed reference is the running maximum 0 of the online softmax
    # that the launch's own tokens continue (-inf, no key, in an empty
    # split).
    if PASSES == 1:
        l = gl.sum(lp, axis=1)
    else:
        l = gl.convert_layout(lp, gl.SliceLayout(1, qk_mma))
    m = gl.where(l > 0, 0.0, float("-inf"))
    if PASSES == 2:
        l1 = gl.convert_layout(lp1, gl.SliceLayout(1, qk_mma))
        m1 = gl.where(l1 > 0, 0.0, float("-inf"))
    # The launch's tokens: token u is the key at L0 + u (L0 + depth(u) for a
    # tree); row t attends u <= t (a tree row: its ancestors and itself).
    # Only the last split owns these tokens; skipping the masked step on the
    # other splits is CTA-uniform. Non-empty splits have p = 0 and alpha = 1;
    # empty splits have p = 0, alpha = 0, l = 0, m = -inf, leaving acc = 0
    # and the stored partial output bitwise identical.
    if s == SPLITS - 1:
        own = _sees(tree_mask, base, qi_tok, kj, TREE) & (kj[None, :] < C)
        cur_keys = cur_k.permute([1, 0]).load(k_op)
        cur_values = cur_v.load(v_op)
        m, l, acc = _softmax_step(q, cur_keys, cur_values, own, m, l, acc)
        if PASSES == 2:
            own1 = _sees(tree_mask, base, qi_tok1, kj, TREE) & (kj[None, :] < C)
            m1, l1, acc1 = _softmax_step(q1, cur_keys, cur_values, own1, m1, l1, acc1)
    mb.stamp(STAGE, trace.COMPUTED)
    _store_pass(mb, acc, l, m, 0, base, s, g, C)
    if PASSES == 2:
        _store_pass(mb, acc1, l1, m1, QP, base, s, g, C)
    if merge_wave0(mb.plan, SPLITS):
        mb.raise_flag("pflag", mb.row_offset(base) + (g * SPLITS + s) * LINE_PAIRS)
    else:
        mb.raise_flag("pflag", mb.row_offset(base) + g * SPLITS + s)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _bf16_pairs(words, N: gl.constexpr):
    """BF16 ``[N, 64]`` from ``[N, 32]`` pair words (:func:`_bf16_word`)."""
    lo = (words & 0xFFFF).to(gl.int16).to(gl.bfloat16, bitcast=True)
    hi = (words >> 16).to(gl.int16).to(gl.bfloat16, bitcast=True)
    return gl.reshape(gl.join(lo, hi), [N, HEAD])


@gluon.jit
def _bf16_word(lo, hi):
    """FP32 ``lo`` and ``hi`` rounded to BF16, as one int32 pair word
    (``lo`` in the low half), in ``lo``'s layout."""
    return (lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    )


@gluon.jit
def merge_stage(mb, task, SPLITS: gl.constexpr, STAGE: gl.constexpr):
    """Merge task ``task`` = q head ``h = task % 32`` of row ``task // 32``:
    the LSE merge, then the gated head norm of the regular path's output
    projection. A lane holds a pair of columns (even and odd), as the pair
    word it puts."""
    mb.stamp(STAGE, trace.START)
    loaded = _merge_load(mb, task, SPLITS)
    mb.stamp(STAGE, trace.READY)
    _merge_finish(loaded, STAGE)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def merge_pair_stage(mb, task, second, SPLITS: gl.constexpr, STAGE: gl.constexpr):
    """:func:`merge_stage` of tasks ``task`` and ``second`` (a CTA's two
    rounds, past 8 rows): both polls and loads before either merge, so the
    second's latency overlaps the first's. Each head computes as alone."""
    mb.stamp(STAGE, trace.START)
    first_loaded = _merge_load(mb, task, SPLITS)
    second_loaded = _merge_load(mb, second, SPLITS)
    mb.stamp(STAGE, trace.READY)
    _merge_finish(first_loaded, STAGE)
    _merge_finish(second_loaded, STAGE)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _merge_load(mb, task, SPLITS: gl.constexpr):
    """The polls and loads of merge task ``task``: returns what
    :func:`_merge_finish` takes."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    KV_HEADS: gl.constexpr = dims.kv_heads(WORLD)
    Q_HEADS: gl.constexpr = dims.q_heads(WORLD)
    GATE_COLS: gl.constexpr = dims.q_width(WORLD)
    row, h, tok = schedule.row_task(mb.plan, task, Q_HEADS)
    # The splits' flags sit in the request's first row (row - tok).
    flag0 = -tok * schedule.row_pairs(mb.plan)
    mb = mb.row(row)
    g = h // GROUP
    hh = h % GROUP
    nw: gl.constexpr = gl.num_warps()
    # [split, pair]: the splits over the waves (and registers), a pair a lane.
    ml: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    P: gl.constexpr = gl.SliceLayout(0, ml)
    s = gl.arange(0, SPLITS, gl.SliceLayout(1, ml))
    j = gl.arange(0, HEAD // 2, P)
    part = ((s[:, None] * KV_HEADS + g) * GROUP + hh) * HEAD + 2 * j[None, :]
    # [pair, quarter] of the gate: a pair's quarters in one thread.
    gq: gl.constexpr = gl.BlockedLayout([1, KSPLIT], [32, 1], [nw, 1], [1, 0])
    gj = gl.arange(0, HEAD // 2, gl.SliceLayout(1, gq))[:, None]
    gk = gl.arange(0, KSPLIT, gl.SliceLayout(0, gq))[None, :]
    g_at = gk * GATE_COLS + h * HEAD + 2 * gj
    if merge_wave0(mb.plan, SPLITS):
        # attn raised split s of group g at (g SPLITS + s) LINE_PAIRS.
        got_glo, got_ghi = _merge_wave0_wait(
            mb, flag0 + g * SPLITS * LINE_PAIRS, h, GATE_COLS, SPLITS
        )
    else:
        # One tagged poll for the flags and the gate's quarters: two polls in a
        # row would add a round trip on the merge's critical path.
        _, got_glo, got_ghi = mb.poll_many(
            ("pflag", "gate", "gate"), (flag0 + g * SPLITS + s, g_at, g_at + 1)
        )
        # Every split's flag is in: the words load after the poll returned.
        gl.barrier()
    p_lo = mb.load_words("part", part).to(gl.float32, bitcast=True)
    p_hi = mb.load_words("part", part + 1).to(gl.float32, bitcast=True)
    lse = mb.load_words("lse", s * Q_HEADS + h).to(gl.float32, bitcast=True)
    return mb, h, j, gk, p_lo, p_hi, lse, got_glo, got_ghi


@gluon.jit
def _merge_wave0_wait(mb, flag_first, h, GATE_COLS: gl.constexpr, SPLITS: gl.constexpr):
    """:func:`_merge_load`'s wait under ``MERGE_WAVE0_POLL``: wave 0 polls
    the ``SPLITS`` flags (``flag_first`` is split 0's; they lie
    ``LINE_PAIRS`` apart)
    and the gate's quarters in one tagged poll while the other waves skip
    it, the CTA meets at a barrier, and every wave loads the gate's pairs
    as :func:`_merge_load`'s default poll returns them. Returns their
    payloads ``(lo, hi)`` in that poll's ``[pair, quarter]`` layout.

    Ordering: wave 0's poll returns only after its loads saw every flag;
    the barrier holds the other waves' loads until then. The partials were
    stored write-through and their stores had landed before the flag was
    put (``raise_flag``), and the waves load them past the caches
    (``load_words``), so no cache holds a stale copy to invalidate. The
    gate's pairs are tagged: every wave checks its pairs' tags
    (``poll_preloaded``), since a cached load may still return the previous
    launch's pair."""
    nw: gl.constexpr = gl.num_warps()
    fl: gl.constexpr = _wave_all_layout(SPLITS, nw)
    split = gl.arange(0, SPLITS, fl)
    GP: gl.constexpr = HEAD // 2 * KSPLIT  # pairs of each gate tensor
    gw: gl.constexpr = _wave_all_layout(GP, nw)
    e = gl.arange(0, GP, gw)
    # e = pair * KSPLIT + quarter: the default poll's [pair, quarter] order.
    g_all = (e % KSPLIT) * GATE_COLS + h * HEAD + 2 * (e // KSPLIT)
    lanes = gl.arange(0, 32 * nw, mailbox.lane_layout(nw))
    # The payloads are discarded: the other waves skip the loop, so theirs
    # are undefined, and the values come from the loads below.
    mb.poll_many_waves(
        ("pflag", "gate", "gate"),
        (flag_first + split * LINE_PAIRS, g_all, g_all + 1),
        (lanes < 32).to(gl.int32),
    )
    # Every split's flag is in, as wave 0 saw it: the loads issue after.
    gl.barrier()
    gq: gl.constexpr = gl.BlockedLayout([1, KSPLIT], [32, 1], [nw, 1], [1, 0])
    gj = gl.arange(0, HEAD // 2, gl.SliceLayout(1, gq))[:, None]
    gk = gl.arange(0, KSPLIT, gl.SliceLayout(0, gq))[None, :]
    g_at = gk * GATE_COLS + h * HEAD + 2 * gj
    # The pairs must carry the launch's tag: a cached (``.cg``) load can
    # return another launch's pair even after wave 0's poll saw this one's
    # (each L2 half of MI455X caches its own copy), so check the tags as
    # load_pairs requires, polling again only for stale pairs.
    loaded = mb.load_pairs(("gate", "gate"), (g_at, g_at + 1))
    lo, hi = mb.poll_preloaded(("gate", "gate"), (g_at, g_at + 1), loaded)
    return lo, hi


@gluon.jit
def _merge_finish(loaded, STAGE: gl.constexpr):
    """The merge and put of what :func:`_merge_load` returned."""
    mb, h, j, gk, p_lo, p_hi, lse, got_glo, got_ghi = loaded
    nw: gl.constexpr = gl.num_warps()
    ml: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    P: gl.constexpr = gl.SliceLayout(0, ml)
    top = gl.max(lse, axis=0)
    w = gl.where(lse == float("-inf"), 0.0, gl.exp2(lse - top))
    inv_w = 1.0 / gl.sum(w, axis=0)
    a_lo = (gl.sum(p_lo * w[:, None], axis=0) * inv_w).to(gl.bfloat16).to(gl.float32)
    a_hi = (gl.sum(p_hi * w[:, None], axis=0) * inv_w).to(gl.bfloat16).to(gl.float32)
    inv = gl.rsqrt(gl.sum(a_lo * a_lo + a_hi * a_hi, axis=0) / HEAD + EPS)
    xlo = got_glo.to(gl.float32, bitcast=True)
    xhi = got_ghi.to(gl.float32, bitcast=True)
    gate_lo = gl.sum(gl.where(gk == 0, xlo, 0.0), axis=1)
    gate_hi = gl.sum(gl.where(gk == 0, xhi, 0.0), axis=1)
    for q in gl.static_range(1, KSPLIT):
        gate_lo = gate_lo + gl.sum(gl.where(gk == q, xlo, 0.0), axis=1)
        gate_hi = gate_hi + gl.sum(gl.where(gk == q, xhi, 0.0), axis=1)
    gate_lo = gl.convert_layout(gate_lo.to(gl.bfloat16).to(gl.float32), P)
    gate_hi = gl.convert_layout(gate_hi.to(gl.bfloat16).to(gl.float32), P)
    z_lo = a_lo * inv * gl.fdiv(1.0, 1.0 + gl.exp(-gate_lo), approx=True)
    z_hi = a_hi * inv * gl.fdiv(1.0, 1.0 + gl.exp(-gate_hi), approx=True)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.put("z", h * (HEAD // 2) + j, _bf16_word(z_lo, z_hi))
