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

"""CPU tests for platform-specific Host write-back stream priority selection."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from tokenspeed_kernel.platform import ArchVersion, PlatformInfo

from tokenspeed.runtime.cache.l2 import executor as l2_executor
from tokenspeed.runtime.cache.transfer import lanes


class _RecordingStreamClass:
    def __init__(self, prio_range: tuple[int, int] | None) -> None:
        self.created_priorities: list[int | None] = []
        self._prio_range = prio_range
        if prio_range is not None:
            self.priority_range = lambda: prio_range

    def __call__(self, priority: int | None = None):
        self.created_priorities.append(priority)
        return ("stream", priority)


class _FakeDeviceModule:
    def __init__(self, prio_range: tuple[int, int] | None) -> None:
        self.Stream = _RecordingStreamClass(prio_range)

    @staticmethod
    def is_available() -> bool:
        return True


def _amd_platform() -> PlatformInfo:
    return PlatformInfo(
        "amd", ArchVersion(12, 5), "gfx1250", 8, 300 << 30, 0.0, 256, 1024, 65536
    )


def _cuda_platform() -> PlatformInfo:
    return PlatformInfo(
        "nvidia", ArchVersion(10, 0), "sm100", 8, 192 << 30, 0.0, 148, 1024, 65536
    )


def test_amd_write_stream_uses_highest_priority() -> None:
    fake_dev = _FakeDeviceModule((0, -1))
    with (
        patch.object(l2_executor, "current_platform", return_value=_amd_platform()),
        patch.object(l2_executor, "device_module", fake_dev),
        patch.object(lanes, "device_module", fake_dev),
    ):
        prio = l2_executor._write_stream_priority()
        stream = lanes.new_cache_stream(prio)
    assert prio == -1
    assert stream == ("stream", -1)
    assert fake_dev.Stream.created_priorities == [-1]


@pytest.mark.parametrize("prio_range", [(0, 0), (1, 0)])
def test_amd_non_isolating_priority_range_raises(
    prio_range: tuple[int, int],
) -> None:
    fake_dev = _FakeDeviceModule(prio_range)
    with (
        patch.object(l2_executor, "current_platform", return_value=_amd_platform()),
        patch.object(l2_executor, "device_module", fake_dev),
    ):
        with pytest.raises(RuntimeError, match="cannot isolate write stream"):
            l2_executor._write_stream_priority()


def test_amd_missing_priority_range_raises_attribute_error() -> None:
    fake_dev = _FakeDeviceModule(None)
    with (
        patch.object(l2_executor, "current_platform", return_value=_amd_platform()),
        patch.object(l2_executor, "device_module", fake_dev),
    ):
        with pytest.raises(AttributeError):
            l2_executor._write_stream_priority()


@pytest.mark.parametrize("exc_type", [RuntimeError, TypeError])
def test_new_cache_stream_does_not_fall_back_on_priority_error(
    exc_type: type[Exception],
) -> None:
    class _FailingStream:
        def __call__(self, priority: int | None = None):
            if priority is not None:
                raise exc_type("unsupported priority")
            return ("default",)

    class _Dev:
        Stream = _FailingStream()

    with patch.object(lanes, "device_module", _Dev()):
        with pytest.raises(exc_type, match="unsupported priority"):
            lanes.new_cache_stream(-1)


def test_cuda_write_stream_keeps_default_priority() -> None:
    fake_dev = _FakeDeviceModule((0, -1))
    with (
        patch.object(l2_executor, "current_platform", return_value=_cuda_platform()),
        patch.object(l2_executor, "device_module", fake_dev),
        patch.object(lanes, "device_module", fake_dev),
    ):
        prio = l2_executor._write_stream_priority()
        stream = lanes.new_cache_stream(prio)
    assert prio is None
    assert stream == ("stream", None)
    assert fake_dev.Stream.created_priorities == [None]
