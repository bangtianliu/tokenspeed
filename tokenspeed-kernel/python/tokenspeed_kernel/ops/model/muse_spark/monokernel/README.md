# Muse Spark decode monokernels

This directory holds the Muse Spark ops: the target's decoder layers and its
DFlash2 draft's layers, draft head, and context write. The design and its
invariants are in
[`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md).
The general API, how a runtime seam calls the ops, and the steps to add a
model are in the
[Qwen4-Exp ops' README](../../qwen4_exp/monokernel/README.md). The gfx950
kernels, their stages, and their placement are in
[`gfx950/monokernel/muse_spark/README.md`](../../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/README.md).
gfx1250 has the target's layer kernel only (`gfx1250/monokernel/muse_spark/`).
Its `rows` traits stop at 8, one request's verify: its 16-row builds spill
registers, and a spilling gfx1250 monokernel miscompiles.
`muse_spark_layer_rows_supported(rows)` tells the runtime how many rows a
launch serves; a step of more rows keeps the regular path.

## The ops

Every launch runs on all ranks of the tensor-parallel group at once (TP8 on
gfx950, TP4 or TP8 on gfx1250; `tensors["world"]` names the group's size and the
packer refuses another), and the ranks exchange values through the Iris
symmetric heap (`peer_bases`). A prepare function returns `None` when the
platform has no kernel for the layer. The draft ops are gfx950's only:
`muse_spark_draft_supported()` tells the runtime whether the draft takes
them.

A packed layer's `features` are its decode kernel's registered features,
the optional operands it takes: `whole_rows`, `draft_tap` (`tap`),
`projection_hand_off` (`proj_in` / `proj_out`) and `warm_next`. gfx950's
takes all four, gfx1250's `whole_rows` and `projection_hand_off`.
`whole_residual` marks a kernel whose residual between launches is whole
rows on every rank (gfx1250's: each rank reduces all columns of the
output projection and of the experts, so its norms need no fabric
exchange): the runtime then hands it whole rows and sets `whole_rows`. A kernel refuses an operand it
does not take rather than drop it, so the runtime passes only those.

| Op | Packs or runs |
|---|---|
| `prepare_muse_spark_layer(tensors=, max_rows=)`, `muse_spark_layer_decode(layer, *, h, a, h_out, a_out, ...)` | One target decoder layer for the rows of one or more requests: a decode row each, or a speculative verify's consecutive tokens (`chain`). `h` is the rank's owned FP32 residual columns and `a` the whole BF16 attention input. A launch can end with the next layer's q / k / v projection (`proj_out`, read as the next launch's `proj_in`). |
| `prepare_muse_spark_draft_layer`, `muse_spark_draft_layer_decode` | One DFlash2 draft layer for the blocks of one or two requests (8 rows each). |
| `prepare_muse_spark_draft_head`, `muse_spark_draft_head_decode` | The draft head: the vocabulary-parallel top 16 of each draft step and the candidate selector's scores. |
| `prepare_muse_spark_draft_context`, `muse_spark_draft_context_decode` | The context write: `fc` and `hidden_norm` of the target's taps, then every draft layer's K and V into the draft cache. |

The caller owns the values that every launch of a step shares:

- The mailbox scratch buffer, of at least each packed layer's
  `scratch_pairs` int64 pairs, at the same offset of the Iris symmetric heap
  on every rank. Nothing clears it.
- The device step counter, which changes once per forward inside the CUDA
  graph. The target layers' launches of one forward alternate the parity of
  `layer_index`, so a launch's peer writes never land in the buffers of the
  launch before it. A draft layer's launch takes its peer copy from the
  parity of `step * 5 + layer_index`, so every draft forward launches all
  five draft layers and changes the step once.

`compile_only=True` compiles a launch without running it, so every rank
compiles each binary before the first launch that needs all ranks.

## Stuck polls

A poll that waits about a minute stops the launch with a GPU error. Before
it stops, it writes what it waited for into the record buffer of
`muse_spark_stuck_record` (`stuck_rec` of the launches), pinned host memory or
a file that outlives the process. A platform without one
(`muse_spark_stuck_record_supported()`) still stops on a stuck poll, without
a record. The record's `describe` turns the records
into one line per stuck poll: the stage, region, row and pair, the tags, and
the wait.
