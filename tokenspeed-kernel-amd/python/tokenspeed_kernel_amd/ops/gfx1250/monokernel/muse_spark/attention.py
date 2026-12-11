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
"""Attention of one Muse Spark TP4 rank: 32 q heads, 4 KV heads.

The gfx950 module (``ops/gfx950/monokernel/muse_spark/attention.py``) on
gfx1250: WMMA instead of MFMA, and whole KV pages through a TDM ring instead
of direct-to-LDS copies. The launch's rows are the consecutive tokens of one
or more requests (``Plan.chain`` a request); row ``t`` of a request is its
token at position ``L0 + t``.

* head, 4 tasks a row: KV head ``g``. The per-head RMS norm of k in FP32
  (gain 1), interleaved RoPE (GPT-J pairs) on sliding layers, one rounding
  to the cache's dtype (BF16, or FP8 e4m3 at unit scale); the rotated k and
  the raw v go to the KV cache slot of the row's token.
* attn, ``4 SPLITS`` tasks a request: KV head ``g``, split ``s``, for every
  row of the request. A task forms the rotated q of its 8 q heads of every
  row (q gain 5.473), one WMMA row per (row, head), and the launch's k and v
  itself from the projection, rounded to the cache's dtype as head rounds
  them: a CTA never reads another CTA's plain store of the same launch.
  Row ``t`` attends keys ``max(0, L0 + t - WINDOW + 1) .. L0 + t`` (from 0
  on a full layer). The splits share the pages of the cached keys before
  ``L0`` (from row 0's first key), a whole number of pages each; a page's
  K and V tiles come through a ring of ``NBUF`` pages, so the next step's
  pages load while one step computes, and the first ones load before the
  projection's poll. A step is two pages on a full layer (their WMMAs and
  exponentials are independent, so they overlap, and one max, rescale and
  pair of barriers serve both) and one on a sliding layer. The keys and
  values widen to BF16 (exactly, from FP8) for BF16 WMMAs with an online
  base-2 softmax. A score tile keeps its rows whole in a wave, so the row
  max and sum reduce in the wave and the weights stay in registers for the
  value WMMA: a page exchanges nothing between waves. The last split also takes the
  launch's tokens, as one more page. A task publishes FP32 ``acc / l`` and
  the LSE of its 8 q heads of each row (an empty split ``-inf``) as plain
  words, then one flag.
* merge, 32 tasks a row, one per q head: after the splits' flags, the LSE
  merge, BF16, then the gated head norm ``bf16(v rsqrt(mean(v^2) + eps)
  sigmoid(gate))``, put in ``z`` for the output projection.

The projection is the qkvg stage's four FP32 K-quarter partial sums: a
value is their sum in quarter order, rounded to BF16.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import (
    GATE_ROW,
    HEAD_DIM,
    K_ROW,
    KV,
    KV_HEADS,
    Q_HEADS,
    QKVG,
    V_ROW,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.qkvg import (
    KSPLIT,
    NEXT_KSPLIT,
    PROJ_WORDS,
)

cdna5 = gl.amd.cdna5
tdm = cdna5.tdm

HEAD = HEAD_DIM
GROUP = gl.constexpr(Q_HEADS // KV_HEADS)  # q heads a KV head: 8
PAGE = gl.constexpr(64)  # tokens a KV page, and the keys of a step
KV_STRIDE = KV  # cache elements a slot: its 4 KV heads
NBUF = gl.constexpr(4)  # pages in LDS: those of a step compute while the rest load
# Pages a step of a full layer's split: two pages' WMMAs and exponentials are
# independent, so they overlap, and the step's barriers serve both. A sliding
# split has one page, so it steps one page at a time.
FULL_STEP = gl.constexpr(2)
WINDOW = 2048  # a sliding layer attends the last 2048 positions, its own included
EPS = gl.constexpr(1e-5)
Q_GAIN = gl.constexpr(5.473006248474121)  # qk_scale_factor as an FP32 norm gain
QK_SCALE = gl.constexpr(0.125 * 1.4426950408889634)  # exp2 softmax of q.k / 8
HEAD_TASKS = KV_HEADS
MERGE_TASKS = Q_HEADS
GATE_COLS = gl.constexpr(QKVG - GATE_ROW)
# A sliding layer's window is 32 pages: 1 a split. Measured faster than 8, 16
# or 64 splits at 1, 8 and 16 rows (more CTAs share the window's loads; the
# merge stays short). A full layer's 64 splits of 4 KV heads fill the
# 256-CTA grid for one request.
SLIDING_SPLITS = 32
FULL_SPLITS = 64


def regions(splits: int) -> tuple[tuple[str, int], ...]:
    heads, kv, group, head = int(Q_HEADS), int(KV_HEADS), int(GROUP), int(HEAD)
    return (
        ("part", splits * kv * group * head),  # FP32 words (half the region)
        ("lse", splits * heads),  # FP32 words (half the region)
        ("pflag", splits * kv),  # a flag per attn task, in its request's first row
        ("z", heads * head // 2),  # BF16 pairs
    )


def stages(
    bases: dict[str, int], splits: int, rows: int, chain: int, own: bool
) -> tuple[Stage, ...]:
    """Head, attn and merge of ``rows`` token rows (requests of ``chain``
    tokens), placed by ``bases``. ``own``: the projection comes from the
    launch's qkvg stage, not from the previous launch (``proj_in``)."""
    head, attn, merge = placement(bases, ("head", "attn", "merge"))
    proj = ("qkvg",) if own else ()
    return (
        Stage("head", int(HEAD_TASKS) * rows, head, reads=proj),
        Stage(
            "attn",
            rows // chain * int(KV_HEADS) * splits,
            attn,
            reads=proj,
            writes=("part", "lse", "pflag"),
        ),
        Stage(
            "merge",
            int(MERGE_TASKS) * rows,
            merge,
            reads=("part", "lse", "pflag", "gate"),
            writes=("z",),
        ),
    )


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
def _mma_rows(QM, nw):
    """WMMA layout of a ``[QM, PAGE]`` score tile whose rows stay whole in a
    wave: the waves take 16-row tiles, and waves past them repeat the tile.
    The softmax's row max and sum then reduce inside a wave, and the row's
    weights are already in the wave that multiplies them into the values, so
    a page exchanges nothing between waves (the repeat costs one small WMMA)."""
    bases = []
    for i in range(min(_log2(QM // 16), _log2(nw))):
        bases.append([1 << i, 0])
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
    loaded from ``proj_in`` (int32 ``[rows, PROJ_WORDS]``, which the
    previous launch stored), its eight K parts added in part order as
    :func:`_quarters` adds them (one part a value: holding all eight spilled
    VGPRs at 8 rows)."""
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
    """Head task ``task``: k head ``task % 4`` of row ``task // 4`` to the KV
    cache.

    Args:
        seq_len: int32 ``[rows]``: ``L + 1`` for the row's token at position
            ``L``.
        slot: int32 or int64 ``[rows]``: KV cache slot of the row's token.
        k_cache, v_cache: BF16 or FP8 e4m3 (unit scale) ``[slots, 4, 64]``.
        cos_sin: FP32 ``[positions, 64]``: ``cos`` of the 32 pairs, then ``sin``
            (unused when ``ROPE`` is false).
        proj_in, PROJ: With ``PROJ`` the projection comes from ``proj_in``
            (:func:`_fetch`), else from the qkvg stage.
    """
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    mb.stamp(STAGE, trace.START)
    row, g, _ = schedule.row_task(mb.plan, task, HEAD_TASKS)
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
    kw, vw = _fetch(
        mb,
        proj_in,
        PROJ,
        (row, row),
        (
            _pair_index(j[:, None], e, GATE_ROW, K_ROW + g * HEAD),
            _pair_index(j[:, None], e, GATE_ROW, V_ROW + g * HEAD),
        ),
    )
    mb.stamp(STAGE, trace.READY)
    lo, hi = _pair_values(kw, e, 1)
    inv = gl.rsqrt(gl.sum(lo * lo + hi * hi, axis=0) / HEAD + EPS)
    lo = lo * inv
    hi = hi * inv
    if ROPE:
        lo, hi = gl.fma(lo, c, -(hi * s)), gl.fma(hi, c, lo * s)
    # The cache keeps the rotated k and the raw v, each rounded once.
    gl.store(k_cache + at, lo.to(kv_dtype))
    gl.store(k_cache + at + 1, hi.to(kv_dtype))
    vlo, vhi = _pair_values(vw, e, 1)
    gl.store(v_cache + at, vlo.to(kv_dtype))
    gl.store(v_cache + at + 1, vhi.to(kv_dtype))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _issue_page(k_cache, v_cache, table, page, last, g, k_slot, v_slot):
    """Start loading logical page ``page``'s K and V tiles of KV head ``g``.
    A page past ``last`` loads ``last`` again, so that every step issues the
    same two loads and waits for the same count (its keys are masked)."""
    physical = gl.load(table + gl.minimum(page, last)).to(gl.int64)
    at = physical * (PAGE * KV_STRIDE) + g * HEAD
    _issue_tile(k_cache + at, k_slot)
    _issue_tile(v_cache + at, v_slot)


@gluon.jit
def _issue_tile(base, buf):
    """Start loading the ``[64, 64]`` tile of one KV head's page at ``base``
    (``KV_STRIDE`` apart a key) into ``buf``."""
    desc = tdm.make_tensor_descriptor(
        base=base,
        shape=(PAGE, HEAD),
        strides=(KV_STRIDE, 1),
        block_shape=(PAGE, HEAD),
        layout=buf.type.layout,
    )
    tdm.async_load(desc, [0, 0], buf)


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
def _softmax_step2(q, ka, va, valid_a, kb, vb, valid_b, m, l, acc):
    """Two pages of the online base-2 softmax, as :func:`_softmax_step` takes
    one: one max, one rescale and one sum for both."""
    qk_mma: gl.constexpr = valid_a.type.layout
    pv_mma: gl.constexpr = acc.type.layout
    sa = cdna5.wmma(q, ka, gl.zeros([q.shape[0], PAGE], gl.float32, qk_mma))
    sb = cdna5.wmma(q, kb, gl.zeros([q.shape[0], PAGE], gl.float32, qk_mma))
    sa = gl.where(valid_a, sa * QK_SCALE, float("-inf"))
    sb = gl.where(valid_b, sb * QK_SCALE, float("-inf"))
    m_new = gl.maximum(m, gl.maximum(gl.max(sa, axis=1), gl.max(sb, axis=1)))
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m - m_safe)
    pa = gl.exp2(sa - m_safe[:, None])
    pb = gl.exp2(sb - m_safe[:, None])
    l = l * alpha + gl.sum(pa, axis=1) + gl.sum(pb, axis=1)
    p_op: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 8)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, pv_mma))[:, None]
    acc = cdna5.wmma(gl.convert_layout(pa.to(gl.bfloat16), p_op), va, acc)
    acc = cdna5.wmma(gl.convert_layout(pb.to(gl.bfloat16), p_op), vb, acc)
    return m_new, l, acc


@gluon.jit
def _page_operands(
    k_ring,
    v_ring,
    page,
    p0,
    p1,
    L0,
    row_first,
    kj,
    vj,
    k_op: gl.constexpr,
    v_op: gl.constexpr,
):
    """Page ``page``'s BF16 keys and values from its ring slot and its score
    mask: keys past ``L0``, before a row's first key, or of a page past the
    split's last (``p1``, a step's padding) are masked."""
    b = (page - p0) % NBUF
    js = page * PAGE + kj
    valid = (js[None, :] < L0) & (js[None, :] >= row_first[:, None]) & (page < p1)
    keys = k_ring.index(b).permute([1, 0]).load(k_op).to(gl.bfloat16)
    values = v_ring.index(b).load(v_op).to(gl.bfloat16)
    # Slots past L0 (or a padding page) may hold anything, NaN included:
    # their weights are 0, and 0 * NaN would poison the sum.
    values = gl.where(((page * PAGE + vj < L0) & (page < p1))[:, None], values, 0.0)
    return keys, values, valid


@gluon.jit
def _q_rows(qb, C: gl.constexpr, layout: gl.constexpr):
    """WMMA rows of q block ``qb`` (16 rows, a (row, head) each) and their
    tokens (rows past the launch's repeat its last)."""
    qr = qb * 16 + gl.arange(0, 16, layout)[:, None]
    return qr, gl.minimum(qr // GROUP, C - 1)


@gluon.jit
def _q_index(qb, base, g, qp, eq, C: gl.constexpr):
    """Token rows and part indices of q block ``qb`` of KV head ``g``'s 8 q
    heads (for :func:`_fetch`)."""
    qr, q_tok = _q_rows(qb, C, gl.SliceLayout(1, qp.type.layout))
    q_at = _pair_index(
        qp[:, :, None], eq, GATE_ROW, ((g * GROUP + qr % GROUP) * HEAD)[:, :, None]
    )
    return (base + q_tok)[:, :, None], q_at


@gluon.jit
def _store_q(q_smem, got, qb, rope, qp, eq, C: gl.constexpr, ROPE: gl.constexpr):
    """Normed, rotated q block ``qb`` from its polled pairs into ``q_smem``
    (rows past the launch's q rows zero)."""
    _, q_tok = _q_rows(qb, C, gl.SliceLayout(1, qp.type.layout))
    q_lo, q_hi = _norm_rope_rows(got, eq, Q_GAIN, rope, q_tok, qp, ROPE)
    q = gl.reshape(gl.join(q_lo, q_hi), [16, HEAD])
    rows = qb * 16 + gl.arange(0, 16, gl.SliceLayout(1, q.type.layout))
    q = gl.where(rows[:, None] < C * GROUP, q, 0.0)
    q_smem.slice(qb * 16, 16).store(q.to(gl.bfloat16))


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
):
    """Attn task ``task`` = (request ``task // (4 SPLITS)``, KV head, split)
    of every row of the request.

    Args:
        seq_len: int32 ``[rows]``, as head_stage takes it (the request's
            first row's is read).
        table: int32 page tables of the requests, one row each (``PAGE``
            tokens a page), ``table_stride`` apart.
        cos_sin, ROPE, proj_in, PROJ: As head_stage takes them.
        LAYER_WINDOW: Attended positions of a sliding layer (``WINDOW``), 0 on
            a full layer.
    """
    C: gl.constexpr = schedule.chain(mb.plan)
    gl.static_assert(C <= 16, "a request's rows are one WMMA tile of 128 rows")
    # One WMMA row per (row, q head): rows past C * GROUP are zero.
    QM: gl.constexpr = max(16, triton.next_power_of_2(C * GROUP))
    nw: gl.constexpr = gl.num_warps()
    qk_mma: gl.constexpr = _mma_rows(QM, nw)
    pv_mma: gl.constexpr = _mma(QM, HEAD, nw)
    q_op: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)
    k_op: gl.constexpr = gl.DotOperandLayout(1, qk_mma, 8)
    v_op: gl.constexpr = gl.DotOperandLayout(1, pv_mma, 8)
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    mb.stamp(STAGE, trace.START)
    req = task // (KV_HEADS * SPLITS)
    g = task % (KV_HEADS * SPLITS) // SPLITS
    s = task % SPLITS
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
    per = (page_hi - page_lo + SPLITS - 1) // SPLITS
    p0 = page_lo + s * per
    p1 = gl.minimum(p0 + per, page_hi)
    last = gl.maximum(page_hi - 1, 0)

    # The first pages load before the poll: they do not depend on this
    # launch, and they arrive while the projections run.
    k_ring = gl.allocate_shared_memory(
        kv_dtype, [NBUF, PAGE, HEAD], _k_smem(kv_dtype.primitive_bitwidth)
    )
    v_ring = gl.allocate_shared_memory(kv_dtype, [NBUF, PAGE, HEAD], _v_smem())
    STEP: gl.constexpr = FULL_STEP if LAYER_WINDOW == 0 else 1
    for i in gl.static_range(NBUF - STEP):
        _issue_page(
            k_cache, v_cache, table, p0 + i, last, g, k_ring.index(i), v_ring.index(i)
        )

    # The launch's k and v (16 rows: rows past C repeat C - 1), then q of the
    # 8 heads of every row, 16 WMMA rows a block into LDS: a thread holds one
    # pair, a wave's 32 lanes a head, as head_stage holds them. One round
    # trip polls k and v, each later one two q blocks: all of q at once at 8
    # rows (128 VGPRs of tagged pairs) spilled, and k, v and two q blocks in
    # one poll (four tensors of 16 pairs a thread) trapped on a full layer.
    q3: gl.constexpr = _pair_layout(3, nw, _parts(PROJ))
    ql: gl.constexpr = gl.SliceLayout(2, q3)
    qp = gl.arange(0, HEAD // 2, gl.SliceLayout(0, ql))[None, :]
    eq = gl.arange(0, 2 * _parts(PROJ), gl.SliceLayout(0, gl.SliceLayout(1, q3)))[
        None, None, :
    ]
    # Row L0's RoPE offset grows with the position (int64); the launch's
    # rows past it are in-tile offsets.
    rope = cos_sin + L0.to(gl.int64) * HEAD
    # 16 rows of k and v: polling fewer (the launch's rows rounded up to a
    # power of two) trapped a full-layer FP8 launch of 8 rows.
    KT: gl.constexpr = 16
    k_tok = gl.minimum(gl.arange(0, KT, gl.SliceLayout(1, ql))[:, None], C - 1)
    k_at = _pair_index(qp[:, :, None], eq, GATE_ROW, K_ROW + g * HEAD)
    v_at = _pair_index(qp[:, :, None], eq, GATE_ROW, V_ROW + g * HEAD)
    k_row = (base + k_tok)[:, :, None]
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [QM, HEAD], plain)
    NQ: gl.constexpr = QM // 16
    got_k, got_v = _fetch(mb, proj_in, PROJ, (k_row, k_row), (k_at, v_at))
    mb.stamp(STAGE, trace.READY)
    if NQ == 1:
        q_rows0, q_at0 = _q_index(0, base, g, qp, eq, C)
        (got_q0,) = _fetch(mb, proj_in, PROJ, (q_rows0,), (q_at0,))
        _store_q(q_smem, got_q0, 0, rope, qp, eq, C, ROPE)
    else:
        for qb in gl.static_range(0, NQ, 2):
            q_rows_a, q_at_a = _q_index(qb, base, g, qp, eq, C)
            q_rows_b, q_at_b = _q_index(qb + 1, base, g, qp, eq, C)
            got_qa, got_qb = _fetch(
                mb, proj_in, PROJ, (q_rows_a, q_rows_b), (q_at_a, q_at_b)
            )
            _store_q(q_smem, got_qa, qb, rope, qp, eq, C, ROPE)
            _store_q(q_smem, got_qb, qb + 1, rope, qp, eq, C, ROPE)
    k_lo, k_hi = _norm_rope_rows(got_k, eq, 1.0, rope, k_tok, qp, ROPE)
    v_lo, v_hi = _pair_values(got_v, eq, 2)
    # The launch's k and v as the cache holds them: rounded once to its
    # dtype, in the first KT rows of a page-sized tile whose other rows are
    # zero (their scores are masked; zero values keep 0 * NaN out).
    cur_k = gl.allocate_shared_memory(gl.bfloat16, [PAGE, HEAD], plain)
    cur_v = gl.allocate_shared_memory(gl.bfloat16, [PAGE, HEAD], plain)
    zl: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [nw, 1], [1, 0])
    cur_k.store(gl.zeros([PAGE, HEAD], gl.bfloat16, zl))
    cur_v.store(gl.zeros([PAGE, HEAD], gl.bfloat16, zl))
    gl.barrier()
    cur_k.slice(0, KT).store(
        gl.reshape(gl.join(k_lo, k_hi), [KT, HEAD]).to(kv_dtype).to(gl.bfloat16)
    )
    cur_v.slice(0, KT).store(
        gl.reshape(gl.join(v_lo, v_hi), [KT, HEAD]).to(kv_dtype).to(gl.bfloat16)
    )

    gl.barrier()
    q = q_smem.load(q_op)
    # Row t's first attended key (a sliding layer's window).
    qi = gl.arange(0, QM, gl.SliceLayout(1, qk_mma))
    qi_tok = gl.minimum(qi // GROUP, C - 1)
    if LAYER_WINDOW == 0:
        row_first = gl.zeros_like(qi_tok)
    else:
        row_first = L0 + qi_tok - LAYER_WINDOW + 1
    m = gl.full([QM], float("-inf"), gl.float32, gl.SliceLayout(1, qk_mma))
    l = gl.zeros([QM], gl.float32, gl.SliceLayout(1, qk_mma))
    acc = gl.zeros([QM, HEAD], gl.float32, pv_mma)
    kj = gl.arange(0, PAGE, gl.SliceLayout(0, qk_mma))
    vj = gl.arange(0, PAGE, gl.SliceLayout(1, v_op))
    for page in range(p0, p1, STEP):
        # Every wave is done with the slots the next loads refill (the
        # previous step's pages).
        gl.barrier()
        for u in gl.static_range(STEP):
            ahead = page + NBUF - STEP + u
            _issue_page(
                k_cache,
                v_cache,
                table,
                ahead,
                last,
                g,
                k_ring.index((ahead - p0) % NBUF),
                v_ring.index((ahead - p0) % NBUF),
            )
        # This step's tiles are in once the later pages' loads are the only
        # ones in flight; another wave loaded part of each tile.
        tdm.async_wait(2 * (NBUF - STEP))
        gl.barrier()
        if STEP == 1:
            keys, values, valid = _page_operands(
                k_ring, v_ring, page, p0, p1, L0, row_first, kj, vj, k_op, v_op
            )
            m, l, acc = _softmax_step(q, keys, values, valid, m, l, acc)
        else:
            ka, va, valid_a = _page_operands(
                k_ring, v_ring, page, p0, p1, L0, row_first, kj, vj, k_op, v_op
            )
            kb, vb, valid_b = _page_operands(
                k_ring, v_ring, page + 1, p0, p1, L0, row_first, kj, vj, k_op, v_op
            )
            m, l, acc = _softmax_step2(q, ka, va, valid_a, kb, vb, valid_b, m, l, acc)
    # No load may still write LDS when the launch moves on.
    tdm.async_wait(0)
    # The launch's tokens: token u is the key at L0 + u; row t attends u <= t.
    gl.barrier()
    own = (kj[None, :] <= qi_tok[:, None]) & (kj[None, :] < C) & (s == SPLITS - 1)
    m, l, acc = _softmax_step(
        q,
        cur_k.permute([1, 0]).load(k_op),
        cur_v.load(v_op),
        own,
        m,
        l,
        acc,
    )
    mb.stamp(STAGE, trace.COMPUTED)
    l_acc = gl.convert_layout(l, gl.SliceLayout(1, pv_mma))
    out = acc / gl.where(l_acc > 0, l_acc, 1.0)[:, None]
    lse = gl.where(l > 0, m + gl.log2(gl.where(l > 0, l, 1.0)), float("-inf"))
    # The stores go out from a blocked layout: the WMMA layouts repeat
    # values over waves.
    ol: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [nw, 1], [1, 0])
    out = gl.convert_layout(out, ol)
    r = gl.arange(0, QM, gl.SliceLayout(1, ol))[:, None]
    c = gl.arange(0, HEAD, gl.SliceLayout(0, ol))[None, :]
    part = ((s * KV_HEADS + g) * GROUP + r % GROUP) * HEAD + c
    # Plain words (row r's copy starts at word 2 row_offset(r)), then the flag.
    mb.store_words(
        "part",
        2 * mb.row_offset(base + gl.minimum(r // GROUP, C - 1)) + part,
        out,
        # (c >= 0) is always true: it broadcasts the row mask to the tile.
        mask=(r < C * GROUP) & (c >= 0),
    )
    ll: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    lse = gl.convert_layout(lse, ll)
    li = gl.arange(0, QM, ll)
    mb.store_words(
        "lse",
        2 * mb.row_offset(base + gl.minimum(li // GROUP, C - 1))
        + s * Q_HEADS
        + g * GROUP
        + li % GROUP,
        lse,
        mask=li < C * GROUP,
    )
    mb.raise_flag("pflag", mb.row_offset(base) + g * SPLITS + s)
    mb.stamp(STAGE, trace.END)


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
    row, h, tok = schedule.row_task(mb.plan, task, MERGE_TASKS)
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
    mb.stamp(STAGE, trace.READY)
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
    mb.stamp(STAGE, trace.END)
