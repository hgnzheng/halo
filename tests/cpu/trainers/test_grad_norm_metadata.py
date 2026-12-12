"""Exercise gradient norm slot reuse with CPU metadata and a synchronous kernel stand-in."""

import pytest
import torch

from halo.trainers.parallelism import grad_clipping


class _CpuShard(torch.Tensor):
    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("busy", [False, True])
def test_norm_reuses_slot_and_refreshes_addresses(monkeypatch, enabled, dtype, busy):
    monkeypatch.setenv("HALO_OPT_REUSE_NORM_METADATA", enabled)
    monkeypatch.setenv("HALO_OPT_FUSED_EP_CLIP", "1")
    monkeypatch.setattr(grad_clipping, "_HAS_TRITON", True)
    monkeypatch.setattr(grad_clipping, "_NORM_MAX_TENSORS", 2)
    monkeypatch.setattr(grad_clipping, "_NORM_RING_SIZE", 1)
    monkeypatch.setattr(grad_clipping, "_NORM_BLOCK_SIZE", 2)
    monkeypatch.setattr(grad_clipping, "_NORM_BLOCKS_PER_PROG", 2)
    monkeypatch.setattr(grad_clipping, "_norm_staging", {})
    monkeypatch.setattr(grad_clipping, "_norm_ring_pos", {})
    grad_clipping._cached_norm_metadata.cache_clear()
    calls = []
    tables = []

    class Event:
        def query(self):
            return not busy

        def record(self, stream):
            calls.append(("record", stream))

    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: "stream")

    class NormKernel:
        def __getitem__(self, grid):
            def launch(base, metadata, nt, out, *, BLOCK_SIZE, BLOCKS_PER_PROG, **_kwargs):
                tables.append(metadata)
                calls.append(("kernel", metadata.data_ptr()))
                first, sizes, offs = metadata.view(3, nt).tolist()
                base = base.as_subclass(torch.Tensor)
                per_prog = BLOCK_SIZE * BLOCKS_PER_PROG
                assert grid == (len(out),)
                for i, (start, n, off) in enumerate(zip(first, sizes, offs, strict=True)):
                    shard = base.as_strided((n,), (1,), storage_offset=base.storage_offset() + off)
                    partials = [t.float().square().sum() for t in shard.split(per_prog)]
                    assert start == (0 if i == 0 else first[i - 1] + (sizes[i - 1] + per_prog - 1) // per_prog)
                    out[start : start + len(partials)] = torch.stack(partials)

            return launch

    monkeypatch.setattr(grad_clipping, "_mt_norm_sq_kernel", NormKernel(), raising=False)
    tensors = torch.arange(30, dtype=dtype).as_subclass(_CpuShard)
    layouts = [(tensors[14:19], tensors[2:5], tensors[22:24]), (tensors[1:6], tensors[16:19], tensors[26:28])]
    for layout in layouts:
        out = grad_clipping._triton_typed_norm_sq(list(layout), "cpu")
        expected = sum(t.as_subclass(torch.Tensor).float().square().sum() for t in layout)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    slot = grad_clipping._norm_staging[0][0]
    stats = grad_clipping._cached_norm_metadata.cache_info()
    if enabled == "1":
        assert (stats.hits, stats.misses) == (2, 2)
        assert calls == [event for table in tables for event in (("kernel", table.data_ptr()), ("record", "stream"))]
        assert tables[0].data_ptr() == slot.device_metadata.data_ptr()
    else:
        assert (stats.hits, stats.misses) == (0, 0)
        assert slot.device_metadata is None
        assert calls == [event for table in tables for event in (("record", "stream"), ("kernel", table.data_ptr()))]
        assert tables[0].data_ptr() == slot.pin.data_ptr()
    assert len({table.data_ptr() for table in tables}) == (4 if busy else 1)
    grad_clipping._cached_norm_metadata.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
