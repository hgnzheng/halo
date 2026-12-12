"""CPU affinity for CUDA training ranks on Linux."""

import ctypes
import logging
import os
import re
import threading
from functools import partial
from pathlib import Path

import torch

from halo.env import env_flag, env_non_negative_int, env_str

logger = logging.getLogger(__name__)

_PCI_DEVICES = Path("/sys/bus/pci/devices")
_CPU_DEVICES = Path("/sys/devices/system/cpu")
_roles = None
_roles_applied = False
_engine_local = threading.local()
_binding: tuple[int, tuple[int, ...] | None] | None = None


def numa_affinity_enabled() -> bool:
    world = os.environ.get("LOCAL_WORLD_SIZE") or ""
    distributed_cuda = (
        world.isdecimal()
        and int(world) > 1
        and bool(os.environ.get("LOCAL_RANK"))
        and os.getenv("CUDA_VISIBLE_DEVICES") != ""
    )
    return env_flag("HALO_OPT_NUMA_AFFINITY", distributed_cuda)


def _cuda_pci_bus_id(device_index: int) -> str:
    # CUDA ordinals follow CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER, including UUID masks.
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    bus_id = ctypes.create_string_buffer(32)
    if (
        driver.cuInit(0)
        or driver.cuDeviceGet(ctypes.byref(device), device_index)
        or driver.cuDeviceGetPCIBusId(bus_id, len(bus_id), device)
    ):
        raise RuntimeError(f"CUDA could not resolve the PCI bus ID for device {device_index}")
    address = bus_id.value.decode("ascii").lower()
    match = re.fullmatch(r"([0-9a-f]{4,8}):([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", address)
    if match is None:
        raise ValueError(f"Invalid CUDA PCI bus ID {address!r}")
    return f"{int(match[1], 16):04x}:{match[2]}"


def _parse_cpulist(cpulist: str) -> set[int]:
    cpus = set()
    for item in cpulist.strip().split(","):
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", item.strip())
        if match is None:
            raise ValueError(f"Invalid CPU list entry {item!r}")
        first = int(match[1])
        last = int(match[2]) if match[2] is not None else first
        if last < first:
            raise ValueError(f"Reversed CPU range {item!r}")
        cpus.update(range(first, last + 1))
    return cpus


def _read_local_cpus(bus_id: str) -> set[int]:
    return _parse_cpulist((_PCI_DEVICES / bus_id / "local_cpulist").read_text())


def _resolve_local_peers(rank: int, local_cpus: set[int]) -> list[int]:
    """Return the ordered local ranks sharing this CPU list, or an empty list if peer topology is unavailable."""
    try:
        world_size = int(os.environ.get("LOCAL_WORLD_SIZE") or 0)
        if not 0 <= rank < world_size:
            return []
        peers = [rank]
        for peer in range(world_size):
            if peer != rank and _read_local_cpus(_cuda_pci_bus_id(peer)) == local_cpus:
                peers.append(peer)
        return sorted(peers)
    except (OSError, RuntimeError, ValueError):
        logger.debug("Could not resolve GPU-local peers, using local rank for CPU slicing", exc_info=True)
        return []


def _resolve_physical_cores(local_cpus: set[int], *, require_siblings: bool = False) -> list[list[int]]:
    """Group logical CPUs by physical core, in order of the first logical CPU in each core."""
    ordered_cpus = sorted(local_cpus)
    core_ids = {}
    for cpu in ordered_cpus:
        if cpu in core_ids:
            continue
        topology = _CPU_DEVICES / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        try:
            siblings = _parse_cpulist(topology.read_text())
        except (OSError, ValueError):
            continue
        if cpu in siblings:
            core_ids.update(dict.fromkeys(siblings, min(siblings)))

    if require_siblings and not local_cpus.issubset(core_ids):
        return []
    cores = {}
    for cpu in ordered_cpus:
        cores.setdefault(core_ids.get(cpu, cpu), []).append(cpu)
    return list(cores.values())


def _resolve_rank_cpus(local_cpus: set[int], allowed: set[int], rank: int, device: int, limit: int | None) -> set[int]:
    cores = _resolve_physical_cores(local_cpus, require_siblings=limit is None)
    peers = _resolve_local_peers(rank, local_cpus) if rank == device else []
    if peers:
        slot = peers.index(rank)
        width, remainder = divmod(len(cores), len(peers))
        start = slot * width + min(slot, remainder)
        stop = start + width + (slot < remainder)
    elif limit is None:
        return set()
    else:
        start = rank * limit
        stop = start + limit

    # Assign physical cores before applying the per-rank mask so differently masked ranks cannot claim siblings.
    available = [min(allowed.intersection(core), default=None) for core in cores[start:stop]]
    return set([cpu for cpu in available if cpu is not None][:limit])


def _bind_existing_workers(target: set[int], background: set[int] | None = None) -> None:
    """Constrain already-created autograd workers to this rank's GPU-local CPU mask."""
    try:
        tasks = list(Path("/proc/self/task").iterdir())
    except OSError:
        return
    for task in tasks:
        try:
            # Linux truncates comm to 15 bytes. Torch names GPU engine threads pt_autograd_N.
            tid = int(task.name)
            engine = task.joinpath("comm").read_text().strip().startswith("pt_autograd")
            if tid == os.getpid() or (not engine and background is None):
                continue
            allowed = os.sched_getaffinity(tid)
            selected = allowed.intersection(target if engine else background)
            if selected and selected != allowed:
                os.sched_setaffinity(tid, selected)
        except OSError:
            # A worker may already have exited, or the launcher may own its affinity.
            continue


def bind_rank_to_gpu_numa(local_rank: int | None = None) -> list[int] | None:
    """Bind the rank's startup thread once and return its CPU list, or None if unavailable.

    Call before starting worker threads so they inherit the mask. An explicit local rank selects that CUDA ordinal.
    Without one, use the current CUDA device.
    """
    global _binding, _roles, _roles_applied
    if not numa_affinity_enabled():
        return None
    pid = os.getpid()
    if _binding is None or _binding[0] != pid:
        cpus = None
        _roles = None
        _roles_applied = False
        try:
            allowed = os.sched_getaffinity(0)
            device = torch.cuda.current_device() if local_rank is None else local_rank
            bus_id = _cuda_pci_bus_id(device)
            local = _read_local_cpus(bus_id)
            rank = int(os.environ.get("LOCAL_RANK") or (local_rank if local_rank is not None else 0))
            local_world = int(os.environ.get("LOCAL_WORLD_SIZE") or 1)
            limit = env_non_negative_int("HALO_OPT_NUMA_CORES_PER_RANK", 0)
            if local_world > 1 and not env_str("HALO_OPT_NUMA_CORES_PER_RANK", "").strip():
                limit = None  # allocate all physical cores in the peer's slice
            target = allowed & local
            if target and limit != 0 and rank >= 0:
                target = _resolve_rank_cpus(local, target, rank, device, limit)
            if target:
                os.sched_setaffinity(0, target)
                if env_flag("HALO_OPT_NUMA_AUTOGRAD_WORKERS", True):
                    if limit != 0 and len(target) >= 3:
                        main, engine, *background = sorted(target)
                        _roles = (pid, main, engine, tuple(background))
                        _bind_existing_workers({engine}, set(background))
                    else:
                        _bind_existing_workers(target)
                cpus = tuple(sorted(target))
                logger.info(
                    "NUMA affinity: rank %s (GPU %d, %s) -> CPUs %s",
                    os.environ.get("RANK") or rank,
                    device,
                    bus_id,
                    cpus,
                )
            elif limit != 0:
                logger.warning(
                    "NUMA affinity: local rank %d (GPU %d, %s) has no allowed CPU in its slice", rank, device, bus_id
                )
            else:
                logger.debug("CUDA device %d (%s) has no CPUs in the current affinity mask", device, bus_id)
        except (AssertionError, AttributeError, OSError, RuntimeError, ValueError):
            logger.debug("Could not set GPU-local CPU affinity", exc_info=True)
        _binding = (pid, cpus)
    return list(_binding[1]) if _binding[1] is not None else None


def finish_rank_thread_placement() -> None:
    """Split the startup CPU set after model/kernel initialization and before the first training forward."""
    global _roles_applied
    if _roles_applied or _roles is None or _roles[0] != os.getpid():
        return
    pid, main, engine, background = _roles
    try:
        tasks = {}
        for task in Path("/proc/self/task").iterdir():
            try:
                tasks[int(task.name)] = (task / "comm").read_text().strip()
            except FileNotFoundError:
                continue
        for tid, name in tasks.items():
            wanted = background
            if tid == pid:
                wanted = {main}
            elif name.startswith("pt_autograd"):
                wanted = {engine}
            try:
                allowed = os.sched_getaffinity(tid)
                selected = allowed.intersection(wanted)
                if selected and selected != allowed:
                    os.sched_setaffinity(tid, selected)
            except OSError:
                continue
        logger.info("Rank thread placement main=%s engine=%s background=%s", main, engine, background)
    except OSError:
        logger.debug("Could not split rank CPU set", exc_info=True)
    _roles_applied = True


def log_rank_placement(model, visits):
    """Report the masks observed after the first backward, including workers created during that step."""
    rank_slice = _binding[1] if _binding and _binding[0] == os.getpid() else None
    engine_masks = set()
    main_mask = None
    try:
        main_mask = tuple(sorted(os.sched_getaffinity(os.getpid())))
        for task in Path("/proc/self/task").iterdir():
            try:
                if (task / "comm").read_text().strip().startswith("pt_autograd"):
                    engine_masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
            except OSError:
                continue
    except (AttributeError, OSError):
        pass
    installed = [
        m for m in model.modules()
        if getattr(getattr(m, "_gradient_checkpointing_func", None), "_ep_scoped", False)
    ]
    enabled = sum(bool(getattr(m, "gradient_checkpointing", False)) for m in installed)
    logger.info(
        "HF rank 0 rank_core_slice=%s main_core=%s autograd_core=%s checkpoint_module_count=%d "
        "checkpoint_modules_enabled=%d original_decoder_visits=%d recomputed_decoder_visits=%d",
        rank_slice, main_mask, sorted(engine_masks), len(installed), enabled, *visits,
    )


def place_recompute_worker() -> None:
    """A late reentrant engine may inherit the already-pinned main thread's mask."""
    if _roles is None or getattr(_engine_local, "plan", None) is _roles:
        return
    pid, main, engine, _ = _roles
    if pid != os.getpid() or threading.get_native_id() == pid:
        return
    try:
        allowed = os.sched_getaffinity(0)
        if (allowed == {main} or engine in allowed) and allowed != {engine}:
            os.sched_setaffinity(0, {engine})
    except OSError:
        pass
    _engine_local.plan = _roles


def _init_loader_worker(worker_id, *, initialize, background, main):
    # Later epochs can fork from the main thread after it took its dedicated core.
    try:
        allowed = os.sched_getaffinity(0)
        selected = set(background) if allowed == {main} else allowed.intersection(background)
        if selected:
            os.sched_setaffinity(0, selected)
    except OSError:
        pass
    if initialize is not None:
        initialize(worker_id)


def place_loader_workers(loader):
    if _roles is not None and _roles[0] == os.getpid():
        base = getattr(loader, "base_dataloader", loader)
        if base.num_workers and getattr(base.worker_init_fn, "func", None) is not _init_loader_worker:
            _, main, _, background = _roles
            base.worker_init_fn = partial(
                _init_loader_worker, initialize=base.worker_init_fn, background=background, main=main
            )
    return loader
