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
"""Model dimensions of one rank of a tensor-parallel group, and the launch
shape.

The group's size, ``world``, is fixed when the server starts: 4 (one
gfx1250 node) or 8 (two 4-GPU trays of one scale-up domain). A plan carries
it (``Plan.world``, read in a kernel with ``schedule.world(mb.plan)``), and
the per-rank widths below are functions of it. Every rank keeps all 256
experts, each sliced over its intermediate dimension (TP, EP1), as the
gfx950 TP8 kernel does.
"""

from tokenspeed_kernel_amd._triton import gl, gluon

POST_EPS = gl.constexpr(1e-8)
PRE_EPS = gl.constexpr(1e-5)

WORLDS = (4, 8)  # the group sizes the kernel serves
HIDDEN = gl.constexpr(8192)
HEAD_DIM = gl.constexpr(64)
HEADS = 128  # the model's q heads
KV_HEADS_ALL = 16  # the model's KV heads
POOLED = gl.constexpr(4096)  # the pooled (pre-expert) width
EXPERTS = gl.constexpr(256)  # routed experts
EXPERT_INTER = 4096  # an expert's intermediate width

# Every launch runs 8 waves a CTA; a GEMV task covers 16 rows a wave.
NUM_WARPS = 8
GEMV_ROWS = gl.constexpr(16 * NUM_WARPS)


@gluon.constexpr_function
def check_world(world: int) -> int:
    """``world`` if the kernel serves a group of that size, else ValueError."""
    if world not in WORLDS:
        raise ValueError(f"the kernel serves a TP group of {WORLDS}, not {world}")
    return world


# The per-rank widths, for host code (int) and, through the constexpr
# functions after them, for kernels. The host helpers are constexpr functions
# too: a kernel's dependency hash refuses a plain function that one of its
# constexpr functions calls (in host code a constexpr function returns its
# plain value) (``owned(WORLD)`` with
# ``WORLD: gl.constexpr = schedule.world(mb.plan)``).
@gluon.constexpr_function
def owned_of(world: int) -> int:
    """Hidden columns a rank owns (``HIDDEN / world``)."""
    return int(HIDDEN) // check_world(world)


@gluon.constexpr_function
def q_heads_of(world: int) -> int:
    """q heads a rank: 32 at TP4, 16 at TP8."""
    return HEADS // check_world(world)


@gluon.constexpr_function
def kv_heads_of(world: int) -> int:
    """KV heads a rank: 4 at TP4, 2 at TP8."""
    return KV_HEADS_ALL // check_world(world)


@gluon.constexpr_function
def q_of(world: int) -> int:
    """The q, output gate and attention widths of a rank."""
    return q_heads_of(world) * int(HEAD_DIM)


@gluon.constexpr_function
def kv_of(world: int) -> int:
    """The k (and v) width of a rank."""
    return kv_heads_of(world) * int(HEAD_DIM)


# The fused projection's rows, in QKVOGateParallelLinear's order: q | k | v | gate.
@gluon.constexpr_function
def k_row_of(world: int) -> int:
    return q_of(world)


@gluon.constexpr_function
def v_row_of(world: int) -> int:
    return k_row_of(world) + kv_of(world)


@gluon.constexpr_function
def gate_row_of(world: int) -> int:
    return v_row_of(world) + kv_of(world)


@gluon.constexpr_function
def qkvg_of(world: int) -> int:
    """The fused projection's rows of a rank."""
    return gate_row_of(world) + q_of(world)


@gluon.constexpr_function
def inter_of(world: int) -> int:
    """A rank's intermediate values of an expert: 1024 at TP4, 512 at TP8."""
    return EXPERT_INTER // check_world(world)


@gluon.constexpr_function
def pool_rows_of(world: int) -> int:
    """Pooled columns of one logical TP shard."""
    return int(POOLED) // check_world(world)


@gluon.constexpr_function
def pool_world(world: int) -> int:
    """Each group of four ranks computes all pooled columns."""
    return min(check_world(world), 4)


@gluon.constexpr_function
def pool_rows_local_of(world: int) -> int:
    """Pool projection rows read by one GPU, including the TP8 twin."""
    return int(POOLED) // pool_world(world)


@gluon.constexpr_function
def node_base(rank):
    return (rank // 4) * 4


@gluon.constexpr_function
def remote_twin(rank, world):
    return rank ^ 4 if world == 8 else rank


@gluon.constexpr_function
def owned(world):
    return owned_of(world)


@gluon.constexpr_function
def q_heads(world):
    return q_heads_of(world)


@gluon.constexpr_function
def kv_heads(world):
    return kv_heads_of(world)


@gluon.constexpr_function
def q_width(world):
    return q_of(world)


@gluon.constexpr_function
def kv_width(world):
    return kv_of(world)


@gluon.constexpr_function
def k_row(world):
    return k_row_of(world)


@gluon.constexpr_function
def v_row(world):
    return v_row_of(world)


@gluon.constexpr_function
def gate_row(world):
    return gate_row_of(world)


@gluon.constexpr_function
def qkvg_rows(world):
    return qkvg_of(world)


@gluon.constexpr_function
def inter(world):
    return inter_of(world)


@gluon.constexpr_function
def pool_rows(world):
    return pool_rows_of(world)


@gluon.constexpr_function
def remote_first_peer(q, rank, world):
    """Peer rank for put-loop step ``q``: on 2-node TP8 (nodes 0..3 and 4..7),
    issue the 4 cross-node peers before the 4 intra-node peers so cross-node
    wire flight overlaps local puts; unchanged at TP4."""
    if world == 8 and rank < 4:
        return q ^ 4
    return q


@gluon.constexpr_function
def red_striped_peer(q, rank, world):
    """Remote-first striped peer order for TP8 ``red`` puts: each node's 4
    senders hit 4 distinct remote receivers at every loop step ``q``, then 4
    distinct local receivers; unchanged when ``world != 8``."""
    if world != 8:
        return q
    return (q ^ 4 ^ (rank & 3)) if rank < 4 else (q ^ (rank & 3))


@gluon.constexpr_function
def rr_striped_peer(p, rank, world):
    """Remote-first striped peer order for TP8 ``rr`` puts: remote 4 peers
    first (4 distinct receivers per step ``p``), intra-node peers next, self
    last; unchanged when ``world != 8``."""
    if world != 8:
        return p
    return rank ^ (7 - p)
