"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.env import env_flag
from halo.hardware import current_device
from halo.kernels.cuda_nvrtc.adam import bucket_norms
from halo.trainers.parallelism.ep_layers import require_ep_config

_NORM_MAX_TENSORS = 1024
_NORM_BLOCK_SIZE = 4096
_NORM_BLOCKS_PER_PROG = 64
_NORM_RING_SIZE = 16


@dataclass
class _NormSlot:
    pin: torch.Tensor
    done: torch.cuda.Event
    device_metadata: torch.Tensor | None = None


_norm_staging: dict[int, list[_NormSlot]] = {}
_norm_ring_pos: dict[int, int] = {}
_norm_staging_lock = Lock()

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["num_tensors"])
    def _mt_norm_sq_kernel(
        base_ptr,
        meta_ptr,
        num_tensors,
        out_ptr,
        TABLE_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_idx = 0
        for level in tl.static_range(10):  # TABLE_SIZE == 1024 == 2**10
            probe = tl.minimum(t_idx + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
            t_idx = tl.where(tl.load(meta_ptr + probe) <= pid, probe, t_idx)
        n = tl.load(meta_ptr + num_tensors + t_idx)
        off = tl.load(meta_ptr + 2 * num_tensors + t_idx)
        first_blk = (pid - tl.load(meta_ptr + t_idx)) * BLOCKS_PER_PROG
        end_blk = tl.minimum(first_blk + BLOCKS_PER_PROG, tl.cdiv(n, BLOCK_SIZE))
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for b in range(first_blk, end_blk):
            idx = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = idx < n
            v = tl.load(base_ptr + off + idx, mask=mask, other=0.0).to(tl.float32)
            acc += v * v
        tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def fused_ep_clip_enabled() -> bool:
    return env_flag("HALO_OPT_FUSED_EP_CLIP", True)


def _norm_program_offsets(numels: tuple[int, ...]) -> tuple[list[int], int]:
    per_prog = _NORM_BLOCK_SIZE * _NORM_BLOCKS_PER_PROG
    first_progs = []
    nprogs = 0
    for n in numels:
        first_progs.append(nprogs)
        nprogs += (n + per_prog - 1) // per_prog
    return first_progs, nprogs


@lru_cache(maxsize=128)
def _cached_norm_metadata(numels: tuple[int, ...]) -> tuple[torch.Tensor, int]:
    first_progs, nprogs = _norm_program_offsets(numels)
    return torch.tensor((first_progs, numels), dtype=torch.int64, device="cpu"), nprogs


def _triton_typed_norm_sq(shards: list[torch.Tensor], device) -> torch.Tensor | None:
    """Single-pass multi-tensor fp32 squared L2 norm for contiguous CUDA bf16 or fp32 tensors of one dtype."""
    if not (_HAS_TRITON and fused_ep_clip_enabled()):
        return None
    first = shards[0]
    dtype = first.dtype
    if not first.is_cuda or dtype not in (torch.bfloat16, torch.float32):
        return None
    dev = first.device
    for t in shards:
        if t.device != dev or t.dtype != dtype or not t.is_contiguous():
            return None
    non_empty = [t for t in shards if t.numel() > 0]
    if not non_empty:
        return torch.zeros((), device=device, dtype=torch.float32)

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    esize = first.element_size()
    reuse_metadata = env_flag("HALO_OPT_REUSE_NORM_METADATA", True)
    total: torch.Tensor | None = None
    for start in range(0, len(non_empty), _NORM_MAX_TENSORS):
        chunk = non_empty[start : start + _NORM_MAX_TENSORS]
        nt = len(chunk)
        base_t = chunk[0]
        base_ptr = base_t.data_ptr()
        offs: list[int] = []
        for t in chunk:
            byte_off = t.data_ptr() - base_ptr
            if byte_off % esize:
                return None
            offs.append(byte_off // esize)
        numels = tuple(t.numel() for t in chunk)
        if reuse_metadata:
            static, nprogs = _cached_norm_metadata(numels)
            offsets = torch.tensor(offs, dtype=torch.int64, device="cpu")
        else:
            first_progs, nprogs = _norm_program_offsets(numels)
            metadata = torch.tensor((first_progs, numels, offs), dtype=torch.int64, device="cpu")
        part = torch.empty(nprogs, device=dev, dtype=torch.float32)
        with _norm_staging_lock:
            slots = _norm_staging.setdefault(dev_idx, [])
            slot_idx = _norm_ring_pos.get(dev_idx, 0)
            # Never overwrite a table while its consumer is pending. An unusually busy ring spills
            # into a private table on this stream; the pinned allocator tracks the async H2D copy.
            if len(slots) <= slot_idx or not slots[slot_idx].done.query():
                meta_pin = torch.empty(3 * _NORM_MAX_TENSORS, dtype=torch.int64, device="cpu", pin_memory=True)
                slot = _NormSlot(meta_pin, torch.cuda.Event())
                if len(slots) <= slot_idx:
                    slots.append(slot)
            else:
                slot = slots[slot_idx]
            meta_view = slot.pin[: 3 * nt].view(3, nt)
            if reuse_metadata:
                meta_view[:2].copy_(static)
                meta_view[2].copy_(offsets)
                if slot.device_metadata is None:
                    slot.device_metadata = torch.empty(slot.pin.numel(), dtype=torch.int64, device=dev)
                meta_dev = slot.device_metadata[: 3 * nt]
                meta_dev.copy_(meta_view.view(-1), non_blocking=True)
            else:
                meta_view.copy_(metadata)
                meta_dev = meta_view.to(dev, non_blocking=True)
                slot.done.record(torch.cuda.current_stream(dev))
            try:
                _mt_norm_sq_kernel[(nprogs,)](
                    base_t,
                    meta_dev,
                    nt,
                    part,
                    TABLE_SIZE=_NORM_MAX_TENSORS,
                    BLOCK_SIZE=_NORM_BLOCK_SIZE,
                    BLOCKS_PER_PROG=_NORM_BLOCKS_PER_PROG,
                    num_warps=8,
                )
            finally:
                if reuse_metadata:
                    # The device slot can only be overwritten once the reader has finished.
                    slot.done.record(torch.cuda.current_stream(dev))
                _norm_ring_pos[dev_idx] = (slot_idx + 1) % _NORM_RING_SIZE
        s = part.sum()
        total = s if total is None else total + s
    assert total is not None
    return total.to(device)


def require_l2(norm_type, path: str) -> None:
    """Every distributed clip sums squared L2 shard norms across ranks, so any other norm would come back silently
    wrong."""
    if norm_type != 2:
        raise ValueError(
            f"{path} gradient clipping sums squared L2 norms across shards and supports norm_type=2 only, "
            f"got {norm_type}."
        )


def trainable_clip_params(parameters) -> list[nn.Parameter]:
    """``parameters`` may be a module or a one-shot iterable. Returns empty rather than short-circuit: the distributed
    clips issue collectives, so the caller answers with a zero norm."""
    if hasattr(parameters, "parameters"):
        parameters = parameters.parameters()
    return [p for p in parameters if p.requires_grad]


def is_clipping_enabled(max_norm) -> bool:
    """``max_grad_norm <= 0`` or unset disables clipping (HF's convention), where scaling by ``0 / norm`` would zero
    every gradient. transformers' infinite threshold at ``<= 0`` clips nothing either, so it skips the pass."""
    # Tensor thresholds are masked by clip_coefficient on the gradient device.
    return isinstance(max_norm, torch.Tensor) or (bool(max_norm) and 0 < max_norm < math.inf)


def local_grad_shards(params) -> list[torch.Tensor]:
    """``_foreach`` ops refuse DTensors and plain tensors together."""
    return [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]


def local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    if _HAS_TRITON and fused_ep_clip_enabled():
        groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
        other: list[torch.Tensor] = []
        for t in shards:
            if t.is_cuda and t.dtype in (torch.bfloat16, torch.float32) and t.is_contiguous() and t.numel() > 0:
                groups.setdefault((t.device, t.dtype), []).append(t)
            else:
                other.append(t)
        if groups:
            acc: torch.Tensor | None = None
            for group_shards in groups.values():
                fast = _triton_typed_norm_sq(group_shards, device)
                if fast is None:
                    other.extend(group_shards)
                else:
                    acc = fast if acc is None else acc + fast
            if acc is not None:
                if not other:
                    return acc
                norms = torch._foreach_norm(other, dtype=torch.float32)
                return acc + torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


def clip_coefficient(max_norm: float | torch.Tensor, total_norm: torch.Tensor) -> torch.Tensor:
    """``min(1, max_norm / total_norm)``, device-resident. ``nan_to_num`` before the clamp leaves gradients untouched
    on a NaN norm; the epsilon guards an all-zero step, as torch's own clip does."""
    if isinstance(max_norm, torch.Tensor):
        max_norm = max_norm.to(total_norm.device, non_blocking=True)
    ratio = max_norm / (total_norm + 1e-6)
    if isinstance(max_norm, torch.Tensor):
        # A tensor threshold must never pass through bool() or float(), even when clipping is disabled.
        ratio = torch.where((max_norm > 0) & (max_norm < math.inf), ratio, 1.0)
    return ratio.nan_to_num_(nan=1.0).clamp_max_(1.0)


def scale_shards_to_max_norm_(
    shards: list[torch.Tensor], max_norm: float | torch.Tensor, total_norm: torch.Tensor
) -> None:
    """Scale unconditionally, so no path pays a host sync to decide whether to clip; ``max_norm`` is taken as given for
    the same reason."""
    if shards:
        torch._foreach_mul_(shards, clip_coefficient(max_norm, total_norm))


def pp_clip_grad_norm(parameters, max_norm, norm_type=2) -> torch.Tensor:
    """For a stage whose every parameter is a DTensor, each sharded across exactly one stage's DP group, so the world
    sum of local squared norms is the global one."""
    require_l2(norm_type, "Pipeline-parallel")
    shards = local_grad_shards(trainable_clip_params(parameters))
    local = local_grad_norm_sq(shards, device=current_device())
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    total_norm = local.sqrt()
    if is_clipping_enabled(max_norm):
        scale_shards_to_max_norm_(shards, max_norm, total_norm)
    return total_norm


class GradientClippingMixin:
    def _install_ep_clip(self) -> None:
        """A model without EP layers here skipped EP patching and its experts would drift apart silently, so it raises
        at install, as does a missing EP config."""
        if not self._ep_layers():
            raise RuntimeError(
                "EP gradient clipping is being installed on a model with no EP-patched layers, so expert "
                "gradient synchronization will not work and experts on different ranks would silently "
                "diverge. Load the model with EP patching (via load_distributed_model), or drop "
                "expert_parallel_size for a dense model."
            )
        require_ep_config(self._ep_config)

        def sync(params: list) -> None:
            # Before the norm, so the clip runs on fully-synced grads and matches on every rank.
            self._run_deferred_grad_sweep()
            # EP+TP: TP-average replicated grads first, else norms / the shared expert drift across the TP axis.
            if self.parallelism_config.is_tp_mode:
                self._sync_tp_replicated_grads(self._non_expert_params(params))

        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Expert-parallel", sync, defer_to_optimizer=True, defer_expert_div=True
        )

    def _install_tp_clip(self) -> None:
        """TP mixes DTensor params with plain replicated ones, which accelerate's ``torch._foreach_norm`` refuses
        together. Replicated grads are TP-averaged first, else the weights and the norm diverge across the TP group."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Tensor-parallel", self._sync_tp_replicated_grads, defer_to_optimizer=False
        )

    def _install_qlora_clip(self) -> None:
        """Run the QLoRA DP average, a post-backward sweep, ahead of the norm, so every rank clips by the
        same coefficient instead of its own local one."""
        base_clip = self.accelerator.clip_grad_norm_

        def qlora_clip_grad_norm_(parameters, max_norm, norm_type=2):
            self._sync_qlora_grads()
            return base_clip(parameters, max_norm, norm_type)

        self.accelerator.clip_grad_norm_ = qlora_clip_grad_norm_

    def _global_norm_clip(
        self,
        path: str,
        sync: Callable[[list], None],
        *,
        defer_to_optimizer: bool,
        defer_expert_div: bool = False,
    ):
        """A ``clip_grad_norm_`` that runs ``sync``, then clips to the global L2 norm; with ``defer_to_optimizer`` the
        coefficient goes to :meth:`_grad_scale_deferring_optimizer` instead of a pass over the grads."""

        def clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, path)
            params = trainable_clip_params(parameters)
            # Structural, never grad-presence: the sync and the norm issue collectives.
            if not params:
                return torch.tensor(0.0, device=current_device())
            deferred = self._grad_scale_deferring_optimizer(params) if defer_to_optimizer else None
            expert_norm_divisor = 1
            if (
                defer_expert_div
                and deferred is not None
                and fused_ep_clip_enabled()
                and hasattr(self, "_try_defer_expert_grad_sweep")
            ):
                expert_norm_divisor = self._try_defer_expert_grad_sweep(deferred)
                if expert_norm_divisor > 1:
                    if self.parallelism_config.is_tp_mode:
                        self._sync_tp_replicated_grads(self._non_expert_params(params))
                else:
                    sync(params)
            else:
                sync(params)
            global_norm = (
                self._compute_global_grad_norm(params, expert_norm_divisor=expert_norm_divisor)
                if expert_norm_divisor > 1
                else self._compute_global_grad_norm(params)
            )
            # Device-resident: reading the norm back stalls the launch queue.
            if not is_clipping_enabled(max_norm):
                return global_norm
            if deferred is not None:
                if getattr(deferred, "_cuda_hashes", None) is not None and type(max_norm) in (int, float):
                    deferred.defer_grad_norm(global_norm, max_norm)
                else:
                    deferred.defer_grad_scale(clip_coefficient(max_norm, global_norm))
            else:
                scale_shards_to_max_norm_(local_grad_shards(params), max_norm, global_norm)
            return global_norm

        return clip_grad_norm_

    def _packed_ep_norm(self, params: list[nn.Parameter]) -> torch.Tensor | None:
        """COLLECTIVE. Reduce two independent FP32 sums together only if both shard groups tile the same ranks."""
        config = self._ep_config
        if (
            config is None
            or self._device_mesh is not None
            or not self._fsdp_wrapped
            or self._pp_chain_group is not None
            or config.expert_tp_size != 1
            or config.dispatch_ep_group is None
            or not dist.is_initialized()
        ):
            return None
        # Select the group from parameters. A rank with no local gradients must still enter the reduction.
        experts = self._get_sharded_expert_param_ids()
        sharded = next(
            (p for p in self._top_level_model().parameters() if isinstance(p, DTensor) and id(p) not in experts),
            None,
        )
        if sharded is None:
            return None
        group = self._fsdp_shard_group(sharded.device_mesh)
        dispatch = config.dispatch_ep_group
        if group is not dispatch and dist.get_process_group_ranks(group) != dist.get_process_group_ranks(dispatch):
            return None

        device = current_device()
        buckets = self._bucket_grad_shards(params)
        pair = torch.stack([local_grad_norm_sq(buckets[key], device=device) for key in ("fsdp_full", "expert")])
        # Keep replicas outside the collective and retain the original order of the two additions.
        replicas = local_grad_norm_sq(buckets["other"], device=device)
        dist.all_reduce(pair, op=dist.ReduceOp.SUM, group=group)
        return (replicas + pair[0] + pair[1]).sqrt()

    def _grad_scale_deferring_optimizer(self, params: list):
        """Only an optimizer exposing ``defer_grad_scale`` (AdamWBF16) whose parameters with gradients are exactly the
        clipped ones qualifies; any other set would leave a clipped parameter unclipped or scale one the clip did not
        select."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer wrapper
        if optimizer is None or not hasattr(optimizer, "defer_grad_scale"):
            return None
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
        return optimizer if clipped == stepped else None

    def _compute_global_grad_norm(self, params: list[nn.Parameter], *, expert_norm_divisor: int = 1) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages."""
        # A deferred expert divisor has its own norm correction and fused reduction.
        if not hasattr(self, "_try_defer_expert_grad_sweep"):
            packed = self._packed_ep_norm(params)
            if packed is not None:
                return packed
        device = current_device()
        # Only the mesh path consumes TP and DP buckets. Empty buckets otherwise launch
        # one zero-fill each, even in an EP-only row.
        buckets = self._bucket_grad_shards(params)
        names = ("expert", "fsdp_full", "other") if self._device_mesh is None else buckets
        norm_sq = bucket_norms({name: buckets[name] for name in names}) or {
            name: local_grad_norm_sq(buckets[name], device=device) for name in names
        }
        if expert_norm_divisor > 1:
            norm_sq["expert"] = norm_sq["expert"] * (1.0 / (expert_norm_divisor * expert_norm_divisor))
        total_norm_sq = norm_sq["other"]
        ep_cfg = self._ep_config
        fsdp_group = None
        fused_fsdp_ep = False
        if self._device_mesh is not None:
            total_norm_sq = total_norm_sq + self._reduce_shard_norm_buckets(
                norm_sq["tp1d"], norm_sq["tp2d"], norm_sq["dp"]
            )
        elif self._fsdp_wrapped:
            cache_key = (
                id(self._top_level_model()),
                id(ep_cfg),
                getattr(ep_cfg, "expert_tp_size", None),
                id(getattr(ep_cfg, "dispatch_ep_group", None)),
                fused_ep_clip_enabled(),
            )
            cached = getattr(self, "_clip_fsdp_ep_cache", None)
            if cached is not None and cached[0] == cache_key:
                fsdp_group, fused_fsdp_ep = cached[1], cached[2]
            else:
                # Off the first non-expert DTensor *parameter*, which exists in identical order on every rank
                # (unlike the first non-None grad); without one, the stage group, never a cross-stage reduce.
                expert_ids = self._get_sharded_expert_param_ids()
                sharded = next(
                    (
                        p
                        for p in self._top_level_model().parameters()
                        if id(p) not in expert_ids and isinstance(p, DTensor)
                    ),
                    None,
                )
                fsdp_group = self._pp_stage_group if sharded is None else self._fsdp_shard_group(sharded.device_mesh)
                # Fuse FSDP + EP scalar reductions into one all-reduce when both tile the exact same ranks.
                fused_fsdp_ep = (
                    fsdp_group is not None
                    and ep_cfg is not None
                    and ep_cfg.expert_tp_size == 1
                    and ep_cfg.dispatch_ep_group is not None
                    and fused_ep_clip_enabled()
                    and (
                        fsdp_group is ep_cfg.dispatch_ep_group
                        or (
                            dist.is_initialized()
                            and dist.get_process_group_ranks(fsdp_group)
                            == dist.get_process_group_ranks(ep_cfg.dispatch_ep_group)
                        )
                    )
                )
                self._clip_fsdp_ep_cache = (cache_key, fsdp_group, fused_fsdp_ep)
        if fused_fsdp_ep:
            combined = norm_sq["fsdp_full"] + norm_sq["expert"]
            dist.all_reduce(combined, op=dist.ReduceOp.SUM, group=fsdp_group)
            total_norm_sq = total_norm_sq + combined
        else:
            if fsdp_group is not None:
                dist.all_reduce(norm_sq["fsdp_full"], op=dist.ReduceOp.SUM, group=fsdp_group)
                total_norm_sq = total_norm_sq + norm_sq["fsdp_full"]
            # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
            if ep_cfg is not None:
                expert_norm_sq = norm_sq["expert"]
                if ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None:
                    dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)
                if ep_cfg.dispatch_ep_group is not None:
                    dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
                total_norm_sq = total_norm_sq + expert_norm_sq

        if self._pp_chain_group is not None:
            dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self._pp_chain_group)
        return total_norm_sq.sqrt()

    def _bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
        """Declare buckets by topology so even an empty shard joins its group's reduction."""
        expert_ids = self._get_sharded_expert_param_ids()
        # Plain tensors the TP plan sharded by hand (GptOss sinks): disjoint slices, not replicas.
        tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
        # An unused bucket would launch a scalar zero-fill even when no rank needs that mesh.
        names = ("fsdp_full",) if self._device_mesh is None else ("tp1d", "tp2d", "dp")
        shards: dict[str, list[torch.Tensor]] = {name: [] for name in ("expert", *names, "other")}
        for param in params:
            grad = param.grad
            if grad is None:
                continue
            is_dtensor = isinstance(grad, DTensor)
            tp_disjoint = id(param) in tp_sharded_plain_ids
            if id(param) in expert_ids:
                bucket = "expert"
            elif is_dtensor and self._device_mesh is None:
                bucket = "fsdp_full"
            elif is_dtensor or tp_disjoint:
                bucket = self._sharded_grad_bucket(grad, tp_disjoint)
            else:
                bucket = "other"
            shards[bucket].append(grad._local_tensor if is_dtensor else grad)
        return shards

    @staticmethod
    def _sharded_grad_bucket(grad: torch.Tensor, tp_disjoint: bool) -> str:
        """``"tp1d"`` (1D ``tp`` mesh, or a plain TP-disjoint slice under pure TP), ``"tp2d"`` (2D ``(dp, tp)`` mesh,
        or a hand-sliced sink FSDP-sharded over ``dp``), ``"dp"`` (a 1D ``dp`` shard replicated across TP);
        ``tp_disjoint`` separates the last two."""
        dims = mesh_dim_names(getattr(grad, "device_mesh", None))
        if MeshDim.TP in dims:
            return "tp2d" if len(dims) > 1 else "tp1d"
        if tp_disjoint:
            return "tp2d" if dims else "tp1d"
        return "dp"

    def _reduce_shard_norm_buckets(
        self, tp1d_sq: torch.Tensor, tp2d_sq: torch.Tensor, dp_sq: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Each bucket summed over the ranks that tile it, and their total: ``tp1d`` over TP, ``dp`` over
        DP, ``tp2d`` over the ``(dp, tp)`` plane, which is the pipeline stage since other stages hold other layers."""
        if (group := tp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp1d_sq, op=dist.ReduceOp.SUM, group=group)
        if (group := dp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp2d_sq, op=dist.ReduceOp.SUM, group=self._pp_stage_group)
            dist.all_reduce(dp_sq, op=dist.ReduceOp.SUM, group=group)
        return tp1d_sq + tp2d_sq + dp_sq

    @staticmethod
    def _fsdp_shard_group(mesh) -> dist.ProcessGroup:
        """The DP group of a 1D full-shard mesh, the ``dp_shard`` sub-group of a 2D HSDP mesh. Any other shape raises
        rather than fall back to the world group, which under PP spans every stage."""
        if mesh.ndim == 1:
            return mesh.get_group()
        dim_names = mesh_dim_names(mesh)
        if MeshDim.DP_SHARD in dim_names:
            return mesh[MeshDim.DP_SHARD].get_group()
        raise RuntimeError(
            f"Cannot pick an FSDP shard group from a {mesh.ndim}D mesh with dims {dim_names}: "
            f"expected a 1D full-shard mesh or a 2D HSDP mesh carrying {MeshDim.DP_SHARD!r}."
        )

    def _has_mixed_mesh_grads(self, model) -> bool:
        """Always ``False``: HF would send mixed DTensor/plain gradients to its own per-mesh norm, bypassing the
        EP/TP/QLoRA clips that carry the global norm and the grad sweeps."""
        return False
