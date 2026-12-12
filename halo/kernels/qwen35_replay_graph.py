"""One rectangular decoder replay and its vector-Jacobian product, shared across layers."""

import logging
from collections import Counter, defaultdict
from contextlib import nullcontext
from threading import Lock
from weakref import WeakSet, ref

import torch
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.runtime.device_caps import memory_snapshot

logger = logging.getLogger(__name__)
_SEGMENT_LAYOUTS = 2


def recurrent_state_bytes(batch, length):
    # Partial chunks never share state across sequences.
    return batch * ((length + 63) // 64) * 32 * 128 * 128 * 2


def segment_bytes(batch, length):
    """Estimate a layout before model load. Check actual graph pools again after capture."""
    # Two BF16 copies each of projected QKV, gated values and residuals.
    # Include their gradients, the recurrent states and one workspace allowance.
    planes = 2 * (8192 + 4096 + 2048)
    activations = batch * length * planes * 2 + recurrent_state_bytes(batch, length)
    return (512 << 20) + 2 * activations


def segment_pool(memory):
    # Bound both layouts together before the model and optimizer are allocated.
    return min(memory.fresh, memory.ceiling // 16)


def segment_shape(batch, length, budget=None):
    # Each dense row has its own causal history. Variable-length descriptors are checked by the caller.
    return (
        batch > 0 and length > 1
        and (budget is None or segment_bytes(batch, length) * _SEGMENT_LAYOUTS <= budget)
    )


def _segment_fits(entries, shape, family):
    # At most one pre-dispatch pair per mixer and one post-combine pair per
    # shape. A changed policy must miss, never allocate another variant.
    slots = {(saved[1][0][0][:2], saved[0][0]) for saved, _ in entries}
    shapes = {key for key, _ in slots}
    return (shape in shapes or len(shapes) < _SEGMENT_LAYOUTS) and (shape, family) not in slots


def _derivatives(ys, trainable, grads):
    # Router indices are integer outputs, and therefore have no cotangent.
    pairs = [(y, g) for y, g in zip(ys, grads, strict=True) if y.requires_grad]
    return torch.autograd.grad([y for y, _ in pairs], trainable, [g for _, g in pairs])


def _stage_gradients(pair, grads):
    copy_graph_tensors(pair.dys, tuple(g if dst is not None else None for dst, g in zip(pair.dys, grads, strict=True)))



def _bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def copy_graph_tensors(destinations, sources):
    """Batch disjoint graph transfers on one device, preserving the dtype of each tensor."""
    groups = defaultdict(lambda: ([], []))
    for dest, src in zip(destinations, sources, strict=True):
        if dest is None and src is None:
            continue
        # A transposed weight gradient and its empty_like destination can share
        # dense strides. Expanded views need an individual strided copy.
        if src.stride() != dest.stride() or src.dtype != dest.dtype or src.is_neg() or src.is_conj():
            dest.copy_(src)
            continue
        dst_group, src_group = groups[src.dtype]
        dst_group.append(dest)
        src_group.append(src)
    for dst_group, src_group in groups.values():
        if len(src_group) == 1:
            dst_group[0].copy_(src_group[0])
        else:
            torch._foreach_copy_(dst_group, src_group)


def clone_graph_outputs(outputs):
    """Give consumers independent storage before a subsequent replay overwrites the graph buffers."""
    if not env_flag("HALO_OPT_HF_WIDE_GRAPH") or len(outputs) == 1:
        return tuple(x.clone() if x is not None else None for x in outputs)
    owned = tuple(torch.empty_like(x) if x is not None else None for x in outputs)
    copy_graph_tensors(owned, outputs)
    return owned


def _stage_inputs(pair, args):
    if env_flag("HALO_OPT_HF_WIDE_GRAPH"):
        copy_graph_tensors(pair.xs, args)
    else:
        torch._foreach_copy_(pair.xs, args)


def capture_rejected(exc):
    return any(
        message in str(exc).lower()
        for message in (
            "operation not permitted when stream is capturing",
            "capture was invalidated",
            "cudaerrorstreamcaptureunsupported",
            "cudaerrorstreamcaptureinvalidated",
        )
    )


class BorrowedResidual:
    """Keep one original-pass residual private until this layer's addition is queued."""

    def __init__(self, pair, cache):
        self.pair = pair
        self.cache = cache
        self.owner_stream = torch.cuda.current_stream()
        # An EP implementation or a hook can retain the MLP input beyond the
        # current layer. Only the residual has a closed, single-stream consumer.
        self.normalized = pair.ys[1].clone()

    def add_mlp(self, mlp):
        pair = self.pair
        if pair is None or torch.cuda.current_stream(pair.ys[0].device) != self.owner_stream:
            raise RuntimeError("Borrowed decoder residual must be consumed once on its owner stream")
        try:
            out = mlp(self.normalized)
            return pair.ys[0] + (out[0] if isinstance(out, tuple) else out)
        finally:
            with self.cache.lock:
                pair.finished.record(self.owner_stream)
                self.pair = self.normalized = pair.lease = None


class _SavedBuffers:
    """Discover the complete forward state once, while tracing the rectangular body."""

    def __init__(self, inputs):
        self.inputs = {x.untyped_storage().data_ptr() for x in inputs}
        self.buffers = {}

    def pack(self, tensor):
        x = tensor.detach()
        storage = x.untyped_storage()
        address = storage.data_ptr()
        if address and address not in self.inputs and address not in self.buffers:
            # Q/K and their views may overlap. Restore each allocation just once.
            self.buffers[address] = x.as_strided((storage.nbytes() // x.element_size(),), (1,), 0)
        return x


def _snapshot(state):
    """One allocation and one batched copy per dtype, even with narrow graph transfers."""
    groups = defaultdict(list)
    for i, tensor in enumerate(state):
        groups[tensor.dtype].append(i)
    saved = [None] * len(state)
    for indices in groups.values():
        sizes = [state[i].numel() for i in indices]
        storage = state[indices[0]].new_empty(sum(sizes))
        views = storage.split(sizes)
        torch._foreach_copy_(list(views), [state[i] for i in indices])
        for i, view in zip(indices, views, strict=True):
            saved[i] = view
    return tuple(saved)


class _Retained(torch.autograd.Function):
    """Keep several layers live on one capture, restoring saved tensors in reverse order."""

    @staticmethod
    def forward(ctx, pair, cache, *args):
        ctx.pair, ctx.cache = pair, cache
        pair.retained.add(ctx)
        _stage_inputs(pair, args)
        pair.forward_graph.replay()
        state = _snapshot(pair.state)
        ctx.save_for_backward(*args, *state)
        cache.stats.update(retained_forward=1, retained_bytes=_bytes(state))
        return clone_graph_outputs(pair.ys)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        pair, cache = ctx.pair, ctx.cache
        saved = ctx.saved_tensors
        inputs = saved[: len(pair.xs)]
        with cache.lock, torch.cuda.device(inputs[0].device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Nested decoder replay")
            if pair.lease is not None and pair.lease() is not None:
                raise RuntimeError("Decoder graph is leased by a concurrent backward")
            torch.cuda.current_stream().wait_event(pair.finished)
            try:
                copy_graph_tensors((*pair.xs, *pair.state), saved)
                _stage_gradients(pair, grads)
                pair.backward.replay()
                cache.stats.update(retained_backward=1, restored_bytes=_bytes(saved))
                if not torch._C._autograd._get_current_graph_task_keep_graph():
                    pair.retained.discard(ctx)
                return (None, None, *clone_graph_outputs(pair.dxs))
            finally:
                pair.finished.record()


class _Pair:
    """Only private leaves enter capture. No live model leaf accumulates a gradient here."""

    def __init__(self, body, args):
        self.xs = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in args)
        trainable = tuple(x for x in self.xs if x.requires_grad)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())

        def vjp(outputs, cotangents):
            return _derivatives(outputs, trainable, cotangents)

        amp = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda")
        with torch.enable_grad(), torch.autocast("cuda", enabled=amp, dtype=dtype, cache_enabled=False):
            with torch.cuda.stream(side):
                for _ in range(2):
                    ys = body(*self.xs)
                    vjp(ys, tuple(torch.ones_like(y) for y in ys))
                    del ys
            torch.cuda.current_stream().wait_stream(side)
            self.forward_graph = torch.cuda.CUDAGraph()
            self.backward = torch.cuda.CUDAGraph()
            buffers = _SavedBuffers(self.xs)
            retain = env_flag("HALO_OPT_HF_LAYER_STATES")
            hooks = torch.autograd.graph.saved_tensors_hooks(buffers.pack, lambda x: x) if retain else nullcontext()
            with torch.cuda.graph(self.forward_graph, stream=side), hooks:
                ys = body(*self.xs)
            self.state = tuple(buffers.buffers.values())
            self.dys = tuple(torch.empty_like(y) if y.requires_grad else None for y in ys)
            # One private pool for this strict F, B sequence. No other graph uses this pool.
            with torch.cuda.graph(self.backward, stream=side, pool=self.forward_graph.pool()):
                dxs = iter(vjp(ys, self.dys))
                self.dxs = tuple(next(dxs) if x.requires_grad else None for x in self.xs)
            self.ys = tuple(y.detach() for y in ys)
        self.finished = torch.cuda.Event()
        self.lease = None
        self.retained = WeakSet()
        self.io_forward = _bytes(self.xs), _bytes(self.ys)
        self.io_backward = _bytes(self.dys), _bytes(self.dxs)


class _Lease:
    def __init__(self, pair, cache):
        self.pair = pair
        self.cache = cache
        self.consumed = False


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lease, *args):
        ctx.lease = lease
        # Preserve the eager version checks, including for leaves that FSDP swaps between visits.
        ctx.save_for_backward(*args)
        pair = lease.pair
        _stage_inputs(pair, args)
        pair.forward_graph.replay()
        return clone_graph_outputs(pair.ys)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        # Access triggers autograd's saved-version and freed-graph checks.
        _ = ctx.saved_tensors
        lease = ctx.lease
        pair = lease.pair
        with lease.cache.lock, torch.cuda.device(pair.xs[0].device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("A live decoder replay cannot be consumed inside a different CUDA graph")
            torch.cuda.current_stream().wait_event(pair.finished)
            try:
                # A retained graph may request another VJP. Restore the forward workspace first.
                if lease.consumed:
                    pair.forward_graph.replay()
                _stage_gradients(pair, grad_outputs)
                pair.backward.replay()
                dxs = clone_graph_outputs(pair.dxs)
                lease.consumed = True
                # Keep the static inputs for another VJP only if autograd retains this graph.
                # On older engines the context lifetime is a conservative release point.
                keep = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)
                if keep is not None and not keep():
                    ctx.lease = None
                stage, clone = pair.io_backward
                lease.cache.stats.update(backward=1, staged_bytes=stage, cloned_bytes=clone)
                return (None, *dxs)
            finally:
                pair.finished.record()


class DecoderReplayGraphs:
    """Bound memory per device and never reuse a pair with a live consumer."""

    def __init__(self, *, segments=False):
        self.single_document = False
        self.max_length = None
        self.pool_limit = None
        self.steps = 0
        self.segments = segments
        self.sealed = False
        # A fixed-length run compares just the decoder segments. Other graph
        # pools must not consume the eager arm's activation budget.
        self.trial = None
        self.capture_limit = None
        self.input_shape = None
        self.pool_bytes = Counter()
        self.lock = Lock()
        self.entries = {}
        self.retry = Counter()
        self.stats = Counter()

    def _admit_segment(self, device, entries, shape, family):
        # Each hit moves its whole layout to the end. Evict only completed
        # layouts during warmup, never a different policy for the same family.
        if _segment_fits(entries, shape, family):
            return True
        layouts = dict.fromkeys(key[1][0][0][:2] for key, _ in entries)
        if shape in layouts:
            return False
        for oldest in layouts:
            pairs = [pair for key, pair in entries if key[1][0][0][:2] == oldest]
            if any(
                (p.lease is not None and p.lease() is not None) or p.retained or not p.finished.query()
                for p in pairs
            ):
                continue
            self.pool_bytes[device] -= sum(p.footprint for p in pairs)
            entries[:] = [item for item in entries if item[0][1][0][0][:2] != oldest]
            self.stats["evicted_layouts"] += 1
            return True
        return False

    def run(self, policy, body, args, *, existing_only=False, forward_only=False, borrow_residual=False):
        device = args[0].device
        if (
            device.type != "cuda"
            or torch.is_grad_enabled() == forward_only
            or not all(
                type(x) in (torch.Tensor, torch.nn.Parameter)
                and x.device == device
                and x.is_contiguous()
                and x.dtype in (torch.float32, torch.bfloat16)
                and not x.is_neg()
                and not x.is_conj()
                for x in args
            )
            or (not forward_only and not args[0].requires_grad)
        ):
            self.stats["unsupported_inputs"] += 1
            return None
        if self.segments and (
            args[0].ndim != 3 or not segment_shape(*args[0].shape[:2], self.pool_limit)
            or (self.max_length is not None and args[0].shape[1] > self.max_length)
        ):
            self.stats["reject_shape"] += 1
            return None
        return self._run_supported(
            policy, body, args, existing_only=existing_only, forward_only=forward_only, borrow_residual=borrow_residual
        )

    def _run_supported(self, policy, body, args, *, existing_only, forward_only, borrow_residual):
        device = args[0].device
        key = (
            policy,
            tuple((x.shape, x.dtype, x.requires_grad) for x in args),
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            torch.are_deterministic_algorithms_enabled(),
            torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cudnn.deterministic,
        )
        with self.lock, torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                self.stats["nested"] += 1
                return None
            entries = self.entries.setdefault(device, [])
            pair = None
            for saved, candidate in entries:
                if saved == key or (
                    forward_only
                    and saved[0] == key[0]
                    and saved[2:] == key[2:]
                    and len(saved[1]) == len(key[1])
                    and all(a[:2] == b[:2] for a, b in zip(saved[1], key[1], strict=True))
                ):
                    pair = candidate
                    break
            else:
                # Do not pin the last inspected capture during an eviction.
                candidate = None
            if pair is None:
                if (
                    existing_only
                    or forward_only
                    or self.sealed
                    or (
                        not self._admit_segment(device, entries, args[0].shape[:2], policy[0])
                        if self.segments else len(entries) >= (2 if env_flag("HALO_OPT_HF_EXTENDED_GRAPHS", True) else 1)
                    )
                ):
                    self.stats["signature_miss"] += 1
                    return None
                if self.retry[device]:
                    self.retry[device] -= 1
                    self.stats["reject_memory"] += 1
                    return None
                memory = memory_snapshot()
                # Staging, dW clones, scan intermediates and library workspaces. Recheck
                # after capture since the allocator rounds segments and kernels vary by build.
                estimate = (512 << 20) + 8 * _bytes(args)
                if self.segments:
                    estimate = max(estimate, segment_bytes(*args[0].shape[:2]))
                before = torch.cuda.memory_reserved(device)
                pair = None
                limit = self.pool_limit if self.pool_limit is not None else segment_pool(memory)
                if self.capture_limit is not None:
                    limit = min(limit, self.capture_limit)
                if memory.fresh >= estimate and (not self.segments or self.pool_bytes[device] + estimate <= limit):
                    try:
                        if self.trial == "capture":
                            # Keep tracing temporaries out of the outer layer's
                            # saved-tensor probe. It measures the retained VJP below.
                            allocated = torch.cuda.memory_allocated(device)
                            with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, lambda x: x):
                                pair = _Pair(body, args)
                            allocated = max(0, torch.cuda.memory_allocated(device) - allocated)
                        else:
                            pair = _Pair(body, args)
                    except torch.OutOfMemoryError:
                        self.stats["oom"] += 1
                    except RuntimeError as exc:
                        # Only recover from a capture-specific rejection. Surface computation errors.
                        if not capture_rejected(exc):
                            raise
                        logger.warning("Qwen decoder graph capture unavailable: %s", exc)
                        self.stats["capture_error"] += 1
                    if pair is not None and memory_snapshot().fresh == 0:
                        pair = None
                if pair is not None:
                    pool_id = pair.forward_graph.pool()
                    segments = torch.cuda.memory_snapshot()
                    pool_bytes = sum(
                        seg["total_size"]
                        for seg in segments
                        if seg.get("segment_pool_id") == pool_id and seg["device"] == device.index
                    )
                    footprint = pool_bytes + _bytes(pair.xs) + _bytes(getattr(pair, "dys", ()))
                    if self.segments and (not pool_bytes or self.pool_bytes[device] + footprint > limit):
                        self.stats["reject_pool_size"] += 1
                        pair = None
                    else:
                        pair.footprint = footprint
                        if self.trial == "capture":
                            self.stats["capture_allocated"] += allocated
                        self.pool_bytes[device] += footprint
                        self.stats["private_pool_bytes"] += pool_bytes
                delta = torch.cuda.memory_reserved(device) - before
                self.stats["reservation_delta_bytes"] += delta
                logger.info(
                    "Qwen decoder replay on %s: admitted=%s, free before=%d, reservation delta=%d",
                    device,
                    pair is not None,
                    memory.free,
                    delta,
                )
                if pair is None:
                    self.stats["reject_memory"] += 1
                    self.retry[device] = 64
                    return None
                entries.append((key, pair))
            if pair.lease is not None and pair.lease() is not None:
                self.stats["busy"] += 1
                return None
            torch.cuda.current_stream().wait_event(pair.finished)
            if self.segments:
                if not self.sealed and len(entries) > 1:
                    shape = args[0].shape[:2]
                    entries.sort(key=lambda item: item[0][1][0][0][:2] == shape)
                self.stats[policy[0]] += 1
            if forward_only:
                try:
                    _stage_inputs(pair, args)
                    pair.forward_graph.replay()
                    stage, clone = pair.io_forward
                    if borrow_residual:
                        outputs = BorrowedResidual(pair, self)
                        pair.lease = ref(outputs)
                        borrowed = pair.ys[0].numel() * pair.ys[0].element_size()
                        self.stats["borrowed_bytes"] += borrowed
                        clone -= borrowed
                    else:
                        outputs = clone_graph_outputs(pair.ys)
                    self.stats.update(original_forward=1, staged_bytes=stage, cloned_bytes=clone)
                    return outputs
                finally:
                    pair.finished.record()
            if (
                (existing_only or self.trial == "capture")
                and getattr(pair, "state", ())
                and env_flag("HALO_OPT_HF_LAYER_STATES")
            ):
                try:
                    return _Retained.apply(pair, self, *args)
                finally:
                    pair.finished.record()
            lease = _Lease(pair, self)
            pair.lease = ref(lease)
            try:
                outputs = _Replay.apply(lease, *args)
                stage, clone = pair.io_forward
                self.stats.update(forward=1, staged_bytes=stage, cloned_bytes=clone)
                return outputs
            finally:
                pair.finished.record()

    def clear(self):
        """Discard captures at teardown after every consumer and queued copy has finished."""
        with self.lock:
            pairs = [pair for entries in self.entries.values() for _, pair in entries]
            if any(pair.retained or (pair.lease is not None and pair.lease() is not None) for pair in pairs):
                raise RuntimeError("Cannot clear a decoder graph with a live backward state")
            for pair in pairs:
                pair.finished.synchronize()
            if self.entries or self.stats:
                logger.info("Qwen decoder replay totals: %s", dict(self.stats))
            self.sealed = False
            self.steps = 0
            self.trial = self.capture_limit = self.input_shape = None
            self.pool_bytes.clear()
            self.entries.clear()
            self.retry.clear()
            self.stats.clear()


decoder_replay_graphs = DecoderReplayGraphs()
segment_graphs = DecoderReplayGraphs(segments=True)
