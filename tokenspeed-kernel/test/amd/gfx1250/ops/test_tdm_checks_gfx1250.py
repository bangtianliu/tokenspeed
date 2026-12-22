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

"""TDM producer-to-reader ordering in gfx1250 code objects."""

import pytest
from tokenspeed_kernel_amd.ops.gfx1250.tdm_checks import check_tdm_read_barriers

_WAIT = "s_wait_tensorcnt 2\n"
_READ = "ds_load_b128 v[74:77], v0 offset:34816\n"
_SIGNAL = "s_barrier_signal -1\n"
_MEET = "s_barrier_wait -1\n"


@pytest.mark.parametrize(
    "middle",
    ["", _SIGNAL, _MEET, _MEET + _SIGNAL, "s_cbranch_scc1 .Lskip\n" + _SIGNAL + _MEET],
)
def test_shared_tile_requires_cta_barrier(middle):
    with pytest.raises(RuntimeError, match="without a CTA barrier"):
        check_tdm_read_barriers(
            _WAIT + middle + _READ, num_warps=4, private_gemv_weights=False
        )


def test_ten_outstanding_distinguishes_issue_from_consumption():
    ten = "s_wait_tensorcnt 0xa\n"
    issue = "tensor_load_to_lds s[24:27], s[36:43]\n"
    check_tdm_read_barriers(
        ten + issue + ten + _SIGNAL + _MEET + _READ,
        num_warps=4,
        private_gemv_weights=False,
    )
    with pytest.raises(RuntimeError, match="without a CTA barrier"):
        check_tdm_read_barriers(
            ten + issue + ten + _READ, num_warps=4, private_gemv_weights=False
        )


def test_private_weight_exemption_is_local_to_the_caller():
    private = ".loc 4 135 5 ; tdm.py:135:5 @[ gemv.py:247:13 ]\n"
    shared = ".loc 4 135 5 ; tdm.py:135:5 @[ mxgemv.py:193:9 ]\n"
    check_tdm_read_barriers(_WAIT + _READ, num_warps=1, private_gemv_weights=False)
    check_tdm_read_barriers(
        private + _WAIT + _READ, num_warps=8, private_gemv_weights=True
    )
    with pytest.raises(RuntimeError, match="without a CTA barrier"):
        check_tdm_read_barriers(
            private + _WAIT + _READ + shared + _WAIT + _READ,
            num_warps=8,
            private_gemv_weights=True,
        )


def test_two_prologues_can_share_a_barrier_before_an_early_read():
    jump = "s_branch .Ljoin\n"
    prologues = _WAIT + jump + "s_wait_tensorcnt 4\n"
    join = ".Ljoin:\n"
    check_tdm_read_barriers(
        prologues + join + _SIGNAL + _MEET + _READ,
        num_warps=8,
        private_gemv_weights=False,
    )
    with pytest.raises(RuntimeError, match="without a CTA barrier"):
        check_tdm_read_barriers(
            prologues + _SIGNAL + join + _MEET + _READ,
            num_warps=8,
            private_gemv_weights=False,
        )


@pytest.mark.parametrize(
    "reader", ["ds_load_b128", "tensor_store_from_lds", "ds_read_b32", "ds_add_rtn_u32"]
)
def test_issue_after_throttle_does_not_order_lds_reads(reader):
    asm = (
        f"s_wait_tensorcnt 10\ntensor_load_to_lds s[24:27], s[36:43]\n{reader} v0, v1\n"
    )
    with pytest.raises(RuntimeError, match="without a CTA barrier"):
        check_tdm_read_barriers(asm, num_warps=4, private_gemv_weights=False)


def test_unrecognized_outer_caller_cannot_claim_a_private_wait():
    nested = ".loc 4 42 5 ; tdm.py:42:5 @[ gemv.py:222:13 @[ mxgemv.py:193:9 ] ]\n"
    with pytest.raises(RuntimeError, match="without a CTA barrier"):
        check_tdm_read_barriers(
            nested + _WAIT + _READ, num_warps=8, private_gemv_weights=True
        )


def test_throttle_reaches_both_exits_of_local_poll_loop():
    poll = (
        "s_wait_tensorcnt 10\ntensor_load_to_lds s[24:27], s[36:43]\n"
        "1:\ns_cbranch_scc1 2f\ns_cbranch_scc0 1b\n"
    )
    check_tdm_read_barriers(
        poll + "2:\n" + _WAIT + _SIGNAL + _MEET + _READ,
        num_warps=4,
        private_gemv_weights=False,
    )
    with pytest.raises(RuntimeError, match="without a CTA barrier"):
        check_tdm_read_barriers(
            poll + _WAIT + _SIGNAL + _MEET + "2:\n" + _READ,
            num_warps=4,
            private_gemv_weights=False,
        )


def test_expert_refill_requires_the_due_slots_barrier():
    stage = " @[ moe_experts.py:1222:9 @[ layer.py:735:9 ] ] ] ]\n"
    due = (
        ".loc 7 45 5 ; tdm.py:45:5 @[ mxgemv.py:193:9 @[ moe_experts.py:1129:9"
        + stage
        + _WAIT
    )
    refill = (
        ".loc 15 177 5 ; mxgemv.py:177:5 @[ moe_experts.py:938:5 @[ moe_experts.py:1131:13"
        + stage
        + "s_wait_tensorcnt 10\ntensor_load_to_lds s[24:27], s[36:43]\n"
        + _READ
    )
    check_tdm_read_barriers(
        due + _SIGNAL + _MEET + refill, num_warps=8, private_gemv_weights=True
    )
    for prefix in (
        "",
        due,
        due.replace("layer.py:735", "layer.py:737") + _SIGNAL + _MEET,
    ):
        with pytest.raises(RuntimeError, match="without a CTA barrier"):
            check_tdm_read_barriers(
                prefix + refill, num_warps=8, private_gemv_weights=True
            )
