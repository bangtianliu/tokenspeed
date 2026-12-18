# gfx1250 decode monokernels

The gfx1250 (CDNA5, wave32) port of the decode monokernels. The design is
in `docs/design/monokernel.md`. The building blocks and the rules for
writing a stage are in `../../gfx950/monokernel/README.md`. This file lists
only what differs on gfx1250.

## Files

| File | Role |
| --- | --- |
| `mailbox.py` | The tagged-pair mailbox: the gfx950 protocol with gfx12 memory instructions and 32-lane waves. |
| `trace.py` | Per-wave LDS event stamps, read from the gfx12 realtime clock. |
| `gemv.py` | BF16 decode GEMV: TDM streams row-major weight tiles through an LDS ring, and WMMA multiplies up to 16 rows. It returns its sums through `settled`, which waits until the last WMMA has completed: LLVM orders a later LDS or memory read of a WMMA's result only by a count of the VALU ops issued after it, and a WMMA can complete after those, so a store could take the sums before the last K slice. The Muse Spark launcher refuses a layer with such a read (`check_wmma_results_settled`). |
| `mxgemv.py` | MXFP4 decode GEMV: the same ring over the regular path's gfx1250 expert weights (E2M1 bytes and preshuffled E8M0 scales), times up to 16 MXFP4 rows with scaled WMMA. |
| `muse_spark/` | Muse Spark stages at TP4 (`dims.py`): `qkvg.py` (q, k, v and gate projection), `attn_tail.py` (`o_proj` reduced on every rank, K-split on sliding-window layers, and the post-attention norms; every rank keeps whole residual rows, so neither norm crosses the fabric), `moe_route.py` (router and top-8; one int64 max per pass in place of gfx950's wave64 DPP asm), `moe_pool.py` (the pooler, K-split with a reduce hop on the GPU), `moe_experts.py` (MXFP4 experts on `mxgemv.py`; the K-half combine runs in the second half's tasks instead of a separate exr stage) `moe_tail.py` (combine on every rank from ex2's partials put to all ranks, so the post-expert norm needs no fabric exchange; K-split post-expert projection with an on-GPU reduce; layer boundary), `attention.py` (head, attn on a TDM page ring with WMMA, merge) and `layer.py` (every stage as one persistent launch). A stage must not spill VGPRs: a spilling monokernel miscompiles on gfx1250 (lanes of a put dropped, or HSA exception 0x1016), so check `ScratchSize` in the compiled `.amdgcn` after changing a stage. The layer's CTAs wait on each other, so the whole grid must be resident: the launcher refuses a build whose LLVM `; Occupancy` (waves a SIMD) is below what the grid needs on the device's CUs (`check_occupancy`). A stage whose many CTAs wait long on a peer region must throttle its poll (`Mailbox.pre_poll`: wave 0 spins on one pair per producer, then the full poll): thousands of waves spinning on system-scope loads delay the peers' stores into the rank by milliseconds (the unpool poll at one row did). Flag polls throttle this way inside `poll_flags`. Each follows its gfx950 module, with tasks sized for 128-row GEMV tiles. |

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

At 8 rows, length 3000 (all experts routable, two weight sets), the
sliding-window layer went from 108.0 to 102.3 us. The full-attention layer
stayed level, at 109 us: attention there starts about 3.5 us earlier, but
qnext ends about 4 us after out.

## GEMV

The gfx950 GEMVs read weights that the host packs in MFMA lane order. On
gfx1250 the TDM reads `[BN, BK]` tiles of the row-major weight in place, so
no packed copy is needed.

A stage calls `prefetch` before it polls its inputs, so the first
`BUFFERS - 1` tiles stream during the wait. It then stores its rows to LDS,
meets at a barrier, and runs `gemv`.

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

## Tests

`tokenspeed-kernel/test/amd/gfx1250/ops/monokernel/` holds three tests:

- the two-stage example, plain and traced;
- the gfx950 mailbox tests, ported to wave32: fail-stop, stuck records and
  parity;
- the peer exchange at world 2 and 4, through tagged pairs and through
  words under flags.
