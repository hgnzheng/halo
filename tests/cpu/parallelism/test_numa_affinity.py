"""Exercise GPU-local CPU binding without a CUDA device."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from halo.distributed import numa_affinity as numa


@pytest.fixture
def topology(monkeypatch, tmp_path):
    device = tmp_path / "0000:81:00.0"
    device.mkdir()
    cpulist = device / "local_cpulist"
    cpulist.write_text("0-3,8,10-12,64-67\n")
    monkeypatch.setattr(numa, "_binding", None)
    monkeypatch.setattr(numa, "_PCI_DEVICES", tmp_path)
    get_affinity = Mock(return_value={2, 8, 11, 64, 70})
    set_affinity = Mock()
    monkeypatch.setattr(numa.os, "sched_getaffinity", get_affinity, raising=False)
    monkeypatch.setattr(numa.os, "sched_setaffinity", set_affinity, raising=False)
    bus_id = Mock(return_value=device.name)
    monkeypatch.setattr(numa, "_cuda_pci_bus_id", bus_id)
    monkeypatch.setenv("HALO_OPT_NUMA_AFFINITY", "1")
    for name in ("HALO_OPT_NUMA_CORES_PER_RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "RANK"):
        monkeypatch.delenv(name, raising=False)
    return SimpleNamespace(cpulist=cpulist, get_affinity=get_affinity, set_affinity=set_affinity, bus_id=bus_id)


@pytest.mark.parametrize("limit", [None, "0"])
def test_binding_intersects_affinity_and_runs_once(monkeypatch, topology, caplog, limit):
    if limit is not None:
        monkeypatch.setenv("HALO_OPT_NUMA_CORES_PER_RANK", limit)
    caplog.set_level(logging.INFO, logger=numa.__name__)
    mask = numa.bind_rank_to_gpu_numa(3)
    assert mask == [2, 8, 11, 64]
    mask.clear()
    assert numa.bind_rank_to_gpu_numa(3) == [2, 8, 11, 64]
    topology.bus_id.assert_called_once_with(3)
    topology.get_affinity.assert_called_once_with(0)
    topology.set_affinity.assert_called_once_with(0, {2, 8, 11, 64})
    assert caplog.messages == ["NUMA affinity: rank 3 (GPU 3, 0000:81:00.0) -> CPUs (2, 8, 11, 64)"]


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_eight_ranks_get_disjoint_physical_cores_on_two_nodes(monkeypatch, tmp_path, topology, limit):
    pci = tmp_path / "pci"
    cpu_devices = tmp_path / "cpu"
    monkeypatch.setattr(numa, "_PCI_DEVICES", pci)
    monkeypatch.setattr(numa, "_CPU_DEVICES", cpu_devices)
    monkeypatch.setenv("HALO_OPT_NUMA_CORES_PER_RANK", str(limit))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")

    bus_ids = []
    for rank in range(8):
        # Interleave GPU ordinals between NUMA nodes and use equivalent cpulists with different spellings.
        bus_id = f"0000:{rank + 1:02x}:00.0"
        bus_ids.append(bus_id)
        device = pci / bus_id
        device.mkdir(parents=True)
        base = 12 * (rank % 2)
        primary = f"{base}-{base + 11}"
        siblings = f"{base + 24}-{base + 35}"
        local_cpus = f"{primary},{siblings}" if rank < 4 else f"{siblings},{primary}"
        (device / "local_cpulist").write_text(f"{local_cpus}\n")
    topology.bus_id.side_effect = bus_ids.__getitem__
    for core in range(24):
        for cpu in (core, core + 24):
            cpu_topology = cpu_devices / f"cpu{cpu}" / "topology"
            cpu_topology.mkdir(parents=True)
            (cpu_topology / "thread_siblings_list").write_text(f"{core},{core + 24}\n")

    # Keep the simulated topology independent of the test process's actual worker threads.
    worker_binding = Mock()
    monkeypatch.setattr(numa, "_bind_existing_workers", worker_binding)
    monkeypatch.setenv("HALO_OPT_NUMA_AUTOGRAD_WORKERS", "1")
    used_cores = set()
    for rank, first in enumerate([0, 12, 3, 15, 6, 18, 9, 21]):
        monkeypatch.setattr(numa, "_binding", None)
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        # Remove this rank's primary thread so it must select the allowed sibling.
        allowed = set(range(48)) - {first}
        topology.get_affinity.return_value = allowed
        mask = numa.bind_rank_to_gpu_numa(rank)
        width = min(limit, 3)
        assert mask == sorted([first + 24, *range(first + 1, first + width)])
        topology.set_affinity.assert_called_with(0, set(mask))
        if width >= 3:
            worker_binding.assert_called_once_with({mask[1]}, set(mask[2:]))
        else:
            worker_binding.assert_called_once_with(set(mask))
        worker_binding.reset_mock()
        physical = {cpu % 24 for cpu in mask}
        assert len(physical) == len(mask)
        assert used_cores.isdisjoint(physical)
        used_cores.update(physical)


@pytest.mark.parametrize("launcher", ["missing_size", "missing_peer", "different_device_ordinal"])
def test_missing_topology_uses_sorted_cpu_ids_and_falls_back_to_local_rank(monkeypatch, tmp_path, topology, launcher):
    monkeypatch.setattr(numa, "_CPU_DEVICES", tmp_path / "missing")
    monkeypatch.setenv("HALO_OPT_NUMA_CORES_PER_RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    if launcher != "missing_size":
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    if launcher == "missing_peer":
        topology.bus_id.side_effect = [topology.cpulist.parent.name, "0000:82:00.0"]
    device = 0 if launcher == "different_device_ordinal" else 1
    topology.get_affinity.return_value = {0, 1, 3, 8, 9}
    assert numa.bind_rank_to_gpu_numa(device) == [3]
    topology.set_affinity.assert_called_once_with(0, {3})


def test_empty_rank_slice_leaves_affinity_intact(monkeypatch, tmp_path, topology, caplog):
    monkeypatch.setattr(numa, "_CPU_DEVICES", tmp_path / "missing")
    monkeypatch.setenv("HALO_OPT_NUMA_CORES_PER_RANK", "2")
    topology.get_affinity.return_value = {3, 8}
    assert numa.bind_rank_to_gpu_numa(0) is None
    topology.set_affinity.assert_not_called()
    assert "local rank 0 (GPU 0, 0000:81:00.0) has no allowed CPU in its slice" in caplog.text


def test_default_uses_current_cuda_device(monkeypatch, topology):
    monkeypatch.setattr(numa.torch.cuda, "current_device", lambda: 2)
    assert numa.bind_rank_to_gpu_numa() == [2, 8, 11, 64]
    topology.bus_id.assert_called_once_with(2)


def test_no_cuda_device_leaves_affinity_intact(monkeypatch, topology):
    monkeypatch.setattr(numa.torch.cuda, "current_device", Mock(side_effect=AssertionError("CUDA unavailable")))
    assert numa.bind_rank_to_gpu_numa() is None
    topology.bus_id.assert_not_called()
    topology.set_affinity.assert_not_called()


@pytest.mark.parametrize("cpulist", [None, "", "3-0,8", "0-3,x", "0-1,9,66-67"])
def test_unusable_cpu_list_leaves_affinity_intact(topology, cpulist):
    if cpulist is None:
        topology.cpulist.unlink()
    else:
        topology.cpulist.write_text(cpulist)
    assert numa.bind_rank_to_gpu_numa(0) is None
    assert numa.bind_rank_to_gpu_numa(0) is None
    topology.bus_id.assert_called_once_with(0)
    topology.set_affinity.assert_not_called()


def test_missing_linux_affinity_api(monkeypatch, topology):
    monkeypatch.delattr(numa.os, "sched_getaffinity")
    assert numa.bind_rank_to_gpu_numa(0) is None
    topology.bus_id.assert_not_called()
    topology.set_affinity.assert_not_called()


@pytest.mark.parametrize("source", ["bus_id", "set_affinity"])
def test_lookup_or_binding_error_is_nonfatal(topology, source):
    getattr(topology, source).side_effect = OSError("unavailable")
    assert numa.bind_rank_to_gpu_numa(0) is None
    assert numa.bind_rank_to_gpu_numa(0) is None
    getattr(topology, source).assert_called_once()


def test_cuda_driver_resolves_the_visible_device_and_normalizes_address(monkeypatch):
    def device_get(device, ordinal):
        assert ordinal == 3
        device._obj.value = 7
        return 0

    def get_pci_bus_id(buffer, length, device):
        assert device.value == 7 and length == len(buffer)
        buffer.value = b"00000000:AB:00.0"
        return 0

    driver = SimpleNamespace(cuInit=Mock(return_value=0), cuDeviceGet=device_get, cuDeviceGetPCIBusId=get_pci_bus_id)
    load_driver = Mock(return_value=driver)
    monkeypatch.setattr(numa.ctypes, "CDLL", load_driver)
    assert numa._cuda_pci_bus_id(3) == "0000:ab:00.0"
    load_driver.assert_called_once_with("libcuda.so.1")
    driver.cuInit.assert_called_once_with(0)


def test_binding_is_off_by_default(monkeypatch, topology):
    monkeypatch.delenv("HALO_OPT_NUMA_AFFINITY")
    assert numa.bind_rank_to_gpu_numa(0) is None
    topology.get_affinity.assert_not_called()
    monkeypatch.setenv("HALO_OPT_NUMA_AFFINITY", "1")
    assert numa.bind_rank_to_gpu_numa(0) == [2, 8, 11, 64]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
