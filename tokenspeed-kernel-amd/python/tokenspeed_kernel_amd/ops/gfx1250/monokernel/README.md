# gfx1250 decode monokernels

The gfx1250 (CDNA5, wave32) port of the decode monokernels. The design is
in `docs/design/monokernel.md`. The building blocks and the rules for
writing a stage are in `../../gfx950/monokernel/README.md`. This file lists
only what differs on gfx1250.

In Muse Spark TP8 each four-rank node computes all 4096 pooled columns.
The pooler reads 512 rows of its own weight followed by 512 from rank
`rank ^ 4`. Its eight K partials are reduced in the original order. Pred
publishes BF16 pairs to four local peers in global column order. The
regular projection sees the leading shard. Routing, the expert reductions
and the post-expert projection still use the entire TP group.

## Files

| File | Role |
| --- | --- |
| `mailbox.py` | The tagged-pair mailbox: the gfx950 protocol with gfx12 memory instructions and 32-lane waves. |
| `trace.py` | Per-wave LDS event stamps, read from the gfx12 realtime clock. |
| `gemv.py` | BF16 decode GEMV: TDM streams row-major weight tiles through an LDS ring, and WMMA multiplies up to 16 rows. It returns its sums through `settled`, which waits until the last WMMA has completed: LLVM orders a later LDS or memory read of a WMMA's result only by a count of the VALU ops issued after it, and a WMMA can complete after those, so a store could take the sums before the last K slice. The Muse Spark launcher refuses a layer with such a read (`check_wmma_results_settled`). |
| `mxgemv.py` | MXFP4 decode GEMV: the same ring over the regular path's gfx1250 expert weights (E2M1 bytes and preshuffled E8M0 scales), times up to 16 MXFP4 rows with scaled WMMA. |
| `bfgemv.py` | BF16 expert GEMV steps (the BF16 experts of Muse Spark's first and last layers): `mxgemv.py`'s ring and step interface over the regular BF16 MoE's `w13` / `w2`, with WMMA that accumulates in place, so a column's sum is the regular BF16 expert stages' bit for bit. |
| `muse_spark/` | Muse Spark stages at TP4 or TP8 (`dims.py`; the group size `world` is explicit in every plan, and a rank's widths derive from it, TP8 halving each rank's heads, owned columns and expert slice while sums over ranks still run in rank order): `qkvg.py` (q, k, v and gate projection), `attn_tail.py` (`o_proj` reduced on every rank, K-split on sliding-window layers, and the post-attention norms; every rank keeps whole residual rows, so neither norm crosses the fabric), `moe_route.py` (router and top-8; one int64 max per pass in place of gfx950's wave64 DPP asm), `moe_pool.py` (the pooler, K-split with a reduce hop on the GPU), `moe_experts.py` (MXFP4 experts on `mxgemv.py`; the K-half combine runs in the second half's tasks instead of a separate exr stage), `moe_experts_bf16.py` (the BF16 experts of the first and last layers on `bfgemv.py`, in the MXFP4 experts' regions; see "BF16 experts") `moe_tail.py` (combine on every rank from ex2's partials put to all ranks, so the post-expert norm needs no fabric exchange; K-split post-expert projection with an on-GPU reduce; layer boundary), `attention.py` (head, attn on a TDM page ring with WMMA, merge; attn writes the launch's k and v to LDS before it polls q, and past 8 tokens a request runs its softmax in two passes of 64 WMMA rows, which keeps 16-row launches free of spills) and `layer.py` (every stage as one persistent launch). A stage must not spill VGPRs: a spilling monokernel miscompiles on gfx1250 (lanes of a put dropped, or HSA exception 0x1016), so check `ScratchSize` in the compiled `.amdgcn` after changing a stage. A stage whose many CTAs wait long on a peer region must throttle its poll (`Mailbox.pre_poll`: wave 0 spins on one pair per producer, then the full poll): thousands of waves spinning on system-scope loads delay the peers' stores into the rank by milliseconds (the unpool poll at one row did). Flag polls throttle this way inside `poll_flags`. Each follows its gfx950 module, with tasks sized for 128-row GEMV tiles. |

`plan.py`, `schedule.py` and `stuck.py` don't depend on the architecture.
Kernels import them from `ops/gfx950/monokernel`.

## Differences from gfx950

- **Lanes.** A wave has 32 lanes. `lane_layout`, the one-element-per-thread
  types and the stuck-record wave slot all count 32 lanes. A compare writes
  `VCC_LO` only. The poll and stuck-record asm clear `VCC_HI` once, so their
  64-bit lane-mask arithmetic stays as on gfx950.
- **Scopes.** Polls load at `scope:SCOPE_DEV`, or `scope:SCOPE_SYS` for a
  peer region. These replace gfx950's `sc1` and `sc0 sc1`. Word stores
  (`.wt`) and loads (`.cv`) lower to `SCOPE_SYS` bypass accesses.
- **Clock.** `s_memrealtime` is gone. The realtime clock is
  `s_sendmsg_rtn_b64 ..., sendmsg(MSG_RTN_GET_REALTIME)`, followed by a
  `s_wait_kmcnt` wait. It still ticks at 100 MHz.
- **Counters.** Loads and stores have separate counters. A poll waits on
  `s_wait_loadcnt`. A flag publish waits for its stores with
  `_extern.release_wait_stores` (`s_wait_storecnt`).
- **Hazards inside asm.** gfx1250 does not interlock two hazards that the
  gfx950 asm relied on, so the asm waits with `s_wait_alu` before each:
  - a VMEM or LDS access that reads a VGPR the VALU just wrote waits with
    `depctr_va_vdst(0)`;
  - a VALU write to a VGPR that an issued store has yet to read waits with
    `depctr_vm_vsrc(0)`.

  Without these waits the stuck-poll record stores went to a stale address.
- **Barriers.** `gl.barrier()` also waits for the wave's global stores
  (`s_wait_storecnt`). After a stage's peer puts that is an xGMI round trip,
  so a barrier that only guards LDS (a ring buffer's reuse, rows stored to
  LDS) uses `gemv.lds_barrier`, which waits for LDS accesses only. A barrier
  that orders global loads after another wave's poll keeps `gl.barrier()`.
  In the experts' slot loops this took the TP4 layer at 8 rows (all 256
  experts routable, cold weights) from 128.3 to 117.0 us.

## Projection hand-off

Past one row, a launch between two launching layers ends with the next
layer's q | k | v projection (`qnext`, `proj_out`), and the next launch
skips its qkvg stage: head and attn start at once and read the projection
with plain loads (`proj_in`). This follows gfx950's hand-off with gfx1250's
sizes:

- qnext has 160 tasks, each one 128-row block and one K eighth (256 KiB).
  A task's whole weight slice fits in LDS, so a CTA issues it before its
  unr and out tasks and only the GEMV waits for this launch's output.
- out puts the next attention input rows into the local `anx` region as
  tagged pairs, since a CTA never reads another CTA's plain store from the
  same launch. qnext polls its K eighth of them.
- The buffer holds FP32 partial sums, `[K eighth][q | k | v row]` (20480
  int32 words a row). head and attn add the eight parts in order, where
  their own projection adds four.
- With the hand-off, the gate tasks leave CTAs 0 .. 127 to attention and
  move to 192 .. 255, and qnext runs on 96 .. 255 (`HAND_OFF_BASES`).
- Up to 8 rows (`GATE_SPLIT_ROWS`) the gate splits across the two launches
  too, on either kind of layer: the first launch's gnext tasks (CTAs 0 ..,
  which run no qnext or out task) store the FP32 accumulators of each gate
  task's first half after the q | k | v words, and the next launch's gatec
  tasks stream only the second half on top of them, bit for bit the whole
  gate's sums. A full layer's attention shares the gate's CTAs; a sliding
  layer's merge waits for the gate's sums.
- A full layer's attention splits on the gate's CTAs start late and take
  fewer pages (`attention._late_splits`). A request's attention tasks take
  the same block of splits of every KV head (`attention.split_block`), so
  when the late CTAs are the grid's last they hold the last splits of every
  head. A one-request full layer's gatec therefore takes the grid's last
  CTAs (192 .. 255 at TP4, 224 .. 255 at TP8), and at TP8 16 splits of each
  head shed `LATE_PAGES_LAST_ONE_PASS_TP8` pages. Under base 192 at TP8 the
  32 gatec tasks held only one head's splits, and the shed covered both
  heads' upper half (24 against 8 pages a split; the first half ended ~4.5
  us later; 2.2 us a full layer at 131k, 8 rows).

At 8 rows, length 3000 (all experts routable, two weight sets), the
sliding-window layer went from 108.0 to 102.3 us. The full-attention layer
stayed level, at 109 us: attention there starts about 3.5 us earlier, but
qnext ends about 4 us after out.

## Resident sliding-window attention

For single-pass sliding-window launches (`LAYER_WINDOW > 0`, `PASSES == 1`)
whose maximum window page span fits inside the initial prefill slots of each
split (`(LAYER_WINDOW + PAGE - 2) // PAGE + 1 <= SPLITS * (RING - 1)`),
`attn_stage` issues only in-range pages (`p0 + i < p1`) before the Q barrier,
waits once (`tdm.async_wait(0)`) before that barrier, and consumes resident
slots directly in the page loop without refilling. Two-pass launches
(`PASSES > 1`) keep the refill loop to avoid extra register pressure.

## GEMV

The gfx950 GEMVs read weights that the host packs in MFMA lane order. On
gfx1250 the TDM reads `[BN, BK]` tiles of the row-major weight in place, so
no packed copy is needed.

A stage calls `prefetch` before it polls its inputs, so the first
`BUFFERS - 1` tiles stream during the wait. It then stores its rows to LDS,
meets at a barrier, and runs `gemv`.

Each BF16 GEMV wave loads and consumes its own 16 weight rows. This is
the private-weight exception in `check_tdm_read_barriers`. Shared expert
tiles and attention pages require a CTA barrier between the per-wave
tensor wait and the first LDS read.

For two to eight rows and four K parts, each wave reduces one row of
the output projection. Adjacent lanes read the two columns of a pair.
Each adds its parts in order, rounding the last sum to FP32 before
converting to BF16. The even lane collects its neighbor's value and
sends the pair. Only rows in the launch write to peers.

Both GEMVs load weights as streaming (`.cs`): each weight byte is read once
a step, and caching it only evicts the activations and mailbox words the
stages reuse. The TP4 Muse Spark layer at 8 rows went from 121.2 to 113.5 us
(sliding) and from 120.6 to 112.2 us (full); at 16 rows by 12-15%. With eight
rotating weight and KV copies (cold in cache) the 8-row layer takes 114.1 us
(sliding) and 114.8 us (full). Served on four MI455X, single-request GSM8K
decode with `--decode-monokernel` rose from 477.7-481.6 to 535.8-535.9
tok/s per request.

Measured on one MI455X with cold weights at 8 rows (>1 GiB of rotating
copies). One task per CU reads at 8.0-8.6 TB/s and 512 tasks at up to
10 TB/s, on a par with `gemm/fp16/mm.py`. Rings deeper than 4-6 tiles did not
help.

`mxgemv.py` reads the regular MoE path's preprocessed expert weights in
place (`preprocess_gluon_mxfp4_gfx1250_moe_weights`), so the experts need
no second copy. Each step loads a `[BN, BK / 2]` byte tile and its
preshuffled scale row. The step un-shuffles the scales in LDS as
`moe/mxfp4/_common.py` does. Measured the same way, 256 tasks of 128 rows
over 2048 K values (BK 512) read 7.9 TB/s, including launch; BK 256 drops
to 6.2 TB/s.

In the layer, a lane of ex1 or ex2 runs its slots in series, and each slot
pays a poll, a barrier and its puts besides its weights. ex2 therefore runs
16 lanes of 256 columns rather than 8 of 128: the same 256 tasks, half the
slots in series a lane (26 distinct experts at 8 rows: 2 slots a lane, not
4). This took the 8-row bench (all experts routable) from about 100 to 95
us on the sliding-window layer and from 106 to 103 us on the full one.

For two to eight rows, MXFP4 ex1 derives its flag mask from the slot
picks in registers. One wave loads each row of packed xq values, and
eight lanes load a row of scales per step. Both K halves issue before
the stores to LDS. Waves zero the upper eight rows of the value tile.

Up to 8 rows, an ex1 lane waits only for the xq flags of the rows its
slots picked (the slot table is in LDS by then), not for every row's: a
slow xq row holds up only the lanes that need it. The other rows' xq may
still be stale when it loads them; they feed GEMV rows whose results are
not written. This took 1.2 us off the 8-row sliding-window launch at TP8
(358400 tokens) and left the full one unchanged. Past 8 rows the slot
table and xq land together, and ex1 polls every row's flags in the slot
words' round trip.

Each lane loads at most enough slots for eight distinct picks per input
row, rounded up to a power of two. MXFP4 ex2 keeps the row addresses and
picks with each h1 preload so a late pair retries at the same address.
For two to eight rows, each wave uses the same row for words and scales.
It polls a missing pick at the first live row, discards that payload and
zeros the missing row. Waves clear the upper eight rows in LDS before
the matrix multiply.

An ex2 step is half a task's columns over all of K: 128 whole rows of w2
(512 bytes each), so each step loads one contiguous 64 KiB tile and one
contiguous 4 KiB scale row, as ex1's steps are shaped, instead of half of
each of 256 rows.

## BF16 experts

The checkpoint's first and last layers keep BF16 routed experts. Their
launches (`layer_plan(experts_bf16=True)`) run `moe_experts_bf16.py`'s xq,
ex1 and ex2. These read the regular BF16 MoE's `w13_weight` `[E, 2 inter,
4096]` (gate rows, then up rows) and `w2_weight` `[E, 4096, inter]` in place,
and use the same slot table and lanes as the MXFP4 layers.

An expert's partials match the regular BF16 expert stages
(`ops/moe/_triton/bf16.py`, `_route_outputs`) bit for bit, for the same
normed BF16 rows:
- each output column is one chain of in-place-accumulating 16x16x32 WMMAs over
  all of K, in K order;
- the intermediate is `gate * (1 / (1 + exp(-gate))) * up`, the regular
  stage's float order, rounded once to BF16.

Because of that, ex1 never splits K across tasks: a split would add two partial
sums, which the regular path does not. Instead each task streams the gate rows
and the up rows of its 128 intermediate columns side by side.

ex2 reads each slot's rows from LDS once for its 256 output columns: each wave
owns 32 columns, two 16-column WMMA slices (`bfgemv.acc_layout`). LDS
bandwidth bounds these steps, so this cuts a slot's LDS reads by a quarter.
Column tiling does not change a bit.

The stages keep the rows and the intermediates in the MXFP4 experts' `p1`
region (`H1_AT`), which only the MXFP4 ex1 uses, and the xq flags in `xqf`.
So every launch lays out the same scratch, and the MXFP4 builds are
instruction-identical to a tree without these stages.

## Tests

`tokenspeed-kernel/test/amd/gfx1250/ops/monokernel/` holds three tests:

- the two-stage example, plain and traced;
- the gfx950 mailbox tests, ported to wave32: fail-stop, stuck records and
  parity;
- the peer exchange at world 2 and 4, through tagged pairs and through
  words under flags.
