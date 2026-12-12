"""Mini EP1 CUDA kernels and full-loop graph capture.

Two graphs share a private allocation pool. The first replay checks outputs
and gradients against the admitted eager implementation.
"""

import gc
import logging
import time
from contextlib import ExitStack, contextmanager

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from halo.kernels import inkling_mini
from halo.kernels.inkling_fp8_dx import backward_schedule, cache_transposes, prefetch_backward, scratch_leases
from halo.kernels.inkling_loop_lora import collect_loop_gradients
from halo.kernels.inkling_projection_cache import ProjectionCacheError
from halo.kernels.inkling_retention import PROBE_VISIT, WarmupVisits
from halo.kernels.inkling_visits import _VISITS as _VISITS
from halo.kernels.inkling_visits import _verify_visits, _visit_order, visit_plan

logger = logging.getLogger(__name__)


@contextmanager
def _enable_fusions(modules, advanced=True, direct=True):
    # Reentrant backward can run on an autograd worker thread. Module-local
    # flags give that thread the same implementation as the original forward.
    opts = inkling_mini.options
    counts = {} if opts.wave6 or opts.w6_attention or opts.fp8_moe else None
    with ExitStack() as restore:
        seen = set()
        for module in modules:
            pair = getattr(module, "_halo_fp8_experts", None)
            if (
                advanced
                and opts.dense_fp8
                and (hasattr(module, "_inkling_base_pack") or hasattr(module, "_inkling_down_pack"))
            ):
                module._inkling_use_pack = True
                restore.callback(delattr, module, "_inkling_use_pack")
            if advanced and opts.quack_norm and getattr(module, "_inkling_quack_target", False):
                module._inkling_use_quack = True
                restore.callback(delattr, module, "_inkling_use_quack")
            if direct and opts.direct_dx and pair is not None:
                for bank in (pair.gate, pair.down):
                    slot = getattr(bank, "scratch", None)
                    if slot is not None and slot not in seen:
                        seen.add(slot)
                        restore.callback(setattr, slot, "direct", slot.direct)
                        slot.direct = True
            if counts is not None:
                if "_inkling_w6_dispatches" in vars(module):
                    restore.callback(setattr, module, "_inkling_w6_dispatches", module._inkling_w6_dispatches)
                else:
                    restore.callback(delattr, module, "_inkling_w6_dispatches")
                module._inkling_w6_dispatches = counts
            if "_inkling_wave5_fused" in vars(module):
                restore.callback(setattr, module, "_inkling_wave5_fused", module._inkling_wave5_fused)
            else:
                restore.callback(delattr, module, "_inkling_wave5_fused")
            module._inkling_wave5_fused = True
        yield counts


class _FusionScope:
    def __init__(self, modules, adapters=()):
        self.modules = modules
        self.adapters = adapters
        self.loop_gradients = ()
        self.advanced = inkling_mini.options.quack_norm or inkling_mini.options.dense_fp8
        self.direct = inkling_mini.options.direct_dx

    def narrow_to_adapters(self):
        if not self.adapters or self.modules == self.adapters:
            return False
        self.modules = self.adapters
        return True

    def __call__(self):
        return _enable_fusions(self.modules, self.advanced, self.direct)


class ReplayParityError(RuntimeError):
    """The first replay differed from the eager checkpointed trunk."""


def _same_bits(a, b):
    if a is None or b is None:
        return a is b
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def _admit_tensor(reference, actual):
    if not inkling_mini.options.w6_close:
        return _same_bits(reference, actual)
    if reference is None or actual is None:
        return reference is actual
    if reference.shape != actual.shape or reference.dtype != actual.dtype or reference.device != actual.device:
        return False
    if not reference.is_floating_point():
        return torch.equal(reference, actual)
    # A cosine check alone accepts arbitrary gradient rescaling. Compare
    # lengths too, and resolve all reductions with a single host read.
    with torch.no_grad():
        moments = torch.zeros(3, device=reference.device, dtype=torch.float64)
        for a, b in zip(reference.reshape(-1).split(1 << 22), actual.reshape(-1).split(1 << 22), strict=True):
            af, bf = a.float(), b.float()
            moments += torch.stack((torch.dot(af, af), torch.dot(bf, bf), torch.dot(af, bf)))
        a2, b2, dot = moments.unbind()
        na, nb = a2.sqrt(), b2.sqrt()
        close = ((na - nb).abs() < 0.005 * na) & (dot >= 0.995 * na * nb)
        return bool(moments.isfinite().all() & (close | ((a2 == 0) & (b2 == 0))))


@triton.jit
def _lora_ab(
    X,
    A,
    B,
    Base,
    Y,
    Low,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    rank = tl.arange(0, 16)
    k0 = tl.arange(0, BK)
    low = tl.full((BM, 16), 0, tl.float32)
    for i in range(tl.cdiv(K, BK)):
        k = i * BK + k0
        x = tl.load(X + row[:, None] * K + k[None, :], (row[:, None] < M) & (k[None, :] < K), 0)
        a = tl.load(A + rank[:, None] * K + k[None, :], k[None, :] < K, 0)
        low = tl.dot(x, tl.trans(a), low, input_precision="ieee")
    low_cast = low.to(X.dtype.element_ty)
    if tl.program_id(1) == 0:
        tl.store(Low + row[:, None] * 16 + rank[None, :], low_cast, row[:, None] < M)
    b = tl.load(B + col[:, None] * 16 + rank[None, :], col[:, None] < N, 0)
    proj = tl.dot(low_cast, tl.trans(b), input_precision="ieee").to(X.dtype.element_ty)
    delta = (proj.to(tl.float32) * SCALE).to(X.dtype.element_ty)
    offset = row[:, None] * N + col[None, :]
    mask = (row[:, None] < M) & (col[None, :] < N)
    base = tl.load(Base + offset, mask, 0)
    tl.store(Y + offset, base.to(tl.float32) + delta.to(tl.float32), mask)


class LoraAB(torch.autograd.Function):
    """base + scale * B(A(x)); preserve PEFT's output rounding after both GEMMs and scale."""

    @staticmethod
    def forward(ctx, base, x, a, b, scale):
        k, n = x.shape[-1], b.shape[0]
        if (
            a.shape != (16, k)
            or b.shape != (n, 16)
            or base.shape != (*x.shape[:-1], n)
            or x.dtype not in (torch.bfloat16, torch.float32)
            or any(t.device != x.device or t.dtype != x.dtype for t in (a, b, base))
            or min(x.numel(), k, n) == 0
        ):
            raise ValueError("LoRA requires nonempty matching rank-16 projections")
        m = x.numel() // k
        low = torch.empty((m, 16), device=x.device, dtype=x.dtype)
        y = torch.empty_like(base, memory_format=torch.contiguous_format)
        _lora_ab[(triton.cdiv(m, 16), triton.cdiv(n, 128))](
            x.contiguous(),
            a.contiguous(),
            b.contiguous(),
            base.contiguous(),
            y,
            low,
            m,
            k,
            n,
            scale,
            16,
            64,
            128,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, a, b, low)
        ctx.scale = scale
        return y

    @staticmethod
    def backward(ctx, grad):
        x, a, b, low = ctx.saved_tensors
        dz = (grad * ctx.scale).reshape(-1, b.shape[0])
        dl = dz @ b
        return grad, (dl @ a).view_as(x), dl.T @ x.reshape(-1, x.shape[-1]), dz.T @ low, None


@triton.jit
def _expert_glu(
    Packed, Y, DY, DX, count, D: tl.constexpr, G: tl.constexpr, U: tl.constexpr, BWD: tl.constexpr, TILE: tl.constexpr
):
    i = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    idx = (i // D) * (2 * D) + i % D
    gate = tl.load(Packed + idx, i < count, 0).to(tl.float32)
    up = tl.load(Packed + idx + D, i < count, 0).to(tl.float32)
    tg = libdevice.tanh(gate * (1.0 / G))
    tu = libdevice.tanh(up * (1.0 / U))
    sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    cg = G * tg
    cu = U * tu
    if BWD:
        dy = tl.load(DY + i, i < count, 0).to(tl.float32)
        q = dy * cu
        dg = (((q * sig) * G) * tl.fma(-tg, tg, 1.0)) * (1.0 / G) + ((q * cg) * (1.0 - sig)) * sig
        du = (((dy * (cg * sig)) * U) * tl.fma(-tu, tu, 1.0)) * (1.0 / U)
        tl.store(DX + idx, dg, i < count)
        tl.store(DX + idx + D, du, i < count)
    else:
        tl.store(Y + i, (cg * sig) * cu, i < count)


def swiglu_forward(x, g, u):
    width = x.shape[-1] // 2
    y = x.new_empty((*x.shape[:-1], width))
    _expert_glu[(triton.cdiv(y.numel(), 256),)](x, y, y, x, y.numel(), width, g, u, False, 256, enable_fp_fusion=False)
    return y


def swiglu_backward(x, dy, g, u):
    dx = torch.empty_like(x)
    _expert_glu[(triton.cdiv(dy.numel(), 256),)](
        x, dy, dy.contiguous(), dx, dy.numel(), dy.shape[-1], g, u, True, 256, enable_fp_fusion=False
    )
    return dx


class ExpertSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, g, u):
        if packed.shape[-1] % 2 or not packed.numel() or min(g, u) <= 0:
            raise ValueError("expected a nonempty gate/up projection with positive caps")
        x = packed.contiguous()
        ctx.save_for_backward(x)
        ctx.caps = (g, u)
        return swiglu_forward(x, g, u)

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        return swiglu_backward(x, dy, *ctx.caps), None, None


def pack_adam_tables(index, hparams, *, pin):
    """One H2D copy carries both Wave-4b tables. Keep seeds and signed offsets intact."""
    index_bytes = index.numel() * index.element_size()
    data = torch.empty(
        index_bytes + hparams.numel() * hparams.element_size(), dtype=torch.uint8, device="cpu", pin_memory=pin
    )
    data[:index_bytes].view(index.dtype).view_as(index).copy_(index)
    data[index_bytes:].view(hparams.dtype).view_as(hparams).copy_(hparams)
    return data, index_bytes


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, x, *parameters):
        ctx.owner = owner
        ctx.save_for_backward(x, *parameters, *owner.frozen)
        owner.x.copy_(x)
        owner.fwd.replay()
        owner.replays += 1
        owner.pending = True
        return owner.y.detach().clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        g = ctx.owner
        if not g.pending or torch.cuda.current_stream(g.x.device) != g.stream:
            raise RuntimeError("out-of-order or cross-stream Inkling loop backward")
        # Access triggers autograd's version check on the input and weights.
        _ = ctx.saved_tensors
        g.grad_y.copy_(dy)
        with scratch_leases(g.transpose_plans):
            g.bwd.replay()
        # The outer engine may steal returned gradients into Parameter.grad.
        # One allocation per dtype separates them from the next replay's writes.
        owned = [buf.clone() for buf in g.packed]
        grads = [
            None if desc is None else owned[desc[0]].narrow(0, desc[1], desc[2]).view(desc[3])
            for desc in g.grad_layout
        ]
        g.pending = False
        return None, *grads


class FullLoopGraph:
    """Two whole-trunk graphs with a separately replayable head between them.

    body(x) must run the actual deterministic 6+3*12+6 checkpointed layers.
    Static mask tensors and model storage must live as long as this object.
    One private pool is replayed in capture order. If gradients already exist,
    eager checkpoint backward accumulates the tied weights in their native order.
    """

    def __init__(
        self,
        body,
        example,
        parameters,
        layers,
        *,
        fusion_scope=None,
        retain=0,
        selective=0,
        cache_dx=False,
        tapes=None,
        cache_bytes=None,
        select_tapes=None,
    ):
        if len(layers) != 24 or not example.is_cuda or not parameters:
            raise ValueError("expected the fixed-depth CUDA Mini training trunk")
        skip = visit_plan(layers, retain)
        reference_skip = visit_plan(layers, 0)
        policy = inkling_mini.options.w9_policy
        selected_visits = sorted(skip - reference_skip)
        memo = set()
        if policy in {"gate", "experts"}:
            memo.update(selected_visits)
        elif policy == "mixed":
            memo.update(selected_visits[::2])
        memo_options = {"gate_only": policy == "gate", "expected": 1 if policy == "gate" else 2}
        skip -= memo
        if selective and (policy != "visits" or selective > len(selected_visits)):
            raise ValueError("expert-region checkpoints require retained, checkpoint-enabled visits")
        # Nest the sets so one more checkpoint discards one more expert tape.
        memo_options["selective"] = set(selected_visits[:selective])
        fp8 = inkling_mini.options.fp8_moe
        selected = [
            inkling_mini.use_fp8_layer(inkling_mini.options.fp8_moe_mode, i, len(layers)) for i in range(len(layers))
        ]
        if any(
            (getattr(layer.mlp, "_halo_fp8_experts", None) is not None) != use_fp8
            for layer, use_fp8 in zip(layers, selected, strict=True)
        ):
            raise ValueError("Full-loop precision differs from the installed expert banks")
        fp8 = fp8 and inkling_mini.fp8_active(inkling_mini.options.fp8_moe_mode, example.numel() // example.size(-1))
        self.transpose_plans = backward_schedule(layers, _VISITS) if fp8 else {}
        self.eager_body = body
        self.params = tuple(parameters)
        self.frozen = ()
        self.replays = 0
        self.bypasses = 0
        if any(not p.is_leaf or not p.requires_grad or p.device != example.device for p in self.params):
            raise ValueError("graph parameters must be local trainable leaves on the input device")
        self.x = example.detach().clone().requires_grad_(example.requires_grad)
        self.stream = torch.cuda.current_stream(example.device)
        self.pending = False
        other = torch.cuda.Stream(device=example.device)
        other.wait_stream(self.stream)
        self.fwd, self.bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        saved = [p.grad for p in self.params]

        def clear_grads():
            self.x.grad = None
            for p in self.params:
                p.grad = None

        try:
            # Warm both phases on the capture stream, including checkpoint recomputation.
            with (
                torch.cuda.device(example.device),
                torch.cuda.stream(other),
                torch.enable_grad(),
                torch.autocast(
                    "cuda",
                    enabled=torch.is_autocast_enabled("cuda"),
                    dtype=torch.get_autocast_dtype("cuda"),
                    cache_enabled=False,
                ),
            ):
                clear_grads()
                before_cpu = torch.get_rng_state()
                before_cuda = torch.cuda.get_rng_state(example.device)
                # Keep the eager values from this real batch. A nonconstant
                # cotangent exercises the normalization and adapter derivatives.
                started = time.perf_counter()

                # Dense BF16 and FP8 keep different tensors. Price each BF16 visit
                # in its actual attention, residual and message context.
                def probe():
                    if select_tapes is None:
                        return None
                    return WarmupVisits(example.device, example.shape, PROBE_VISIT if fp8 else None)

                profile = probe()
                with _visit_order(layers, reference_skip, profile=profile) as seen:
                    reference = body(self.x)
                    self.grad_y = (
                        torch.linspace(-1.0, 1.0, reference.shape[-1], device=example.device, dtype=reference.dtype)
                        .expand_as(reference)
                        .contiguous()
                    )
                    expected_y = reference.detach().clone()
                    with torch.autocast("cuda", enabled=False):
                        reference.backward(self.grad_y)
                    self._pack_grads()
                    expected_grads, layout = self.packed, self.grad_layout
                _verify_visits(seen, reference_skip)
                del reference
                self.uses_fusions = fusion_scope is not None
                if fusion_scope is not None:
                    clear_grads()
                    # Reentrant backward re-enters Python. Keep the same fusion
                    # scope active for every recompute as for its original visit.
                    logger.info("Mini reference submitted after %.3fs", time.perf_counter() - started)
                    # Try direct dX independently if FP8 dense projections or
                    # Quack change routing. Never compare replay to a rejected graph.
                    while True:
                        measure = probe()
                        with fusion_scope(), _visit_order(layers, reference_skip, profile=measure) as seen:
                            candidate = body(self.x)
                            with torch.autocast("cuda", enabled=False):
                                candidate.backward(self.grad_y)
                            self._pack_grads()
                        _verify_visits(seen, reference_skip)
                        self.uses_fusions = (
                            layout == self.grad_layout
                            and _admit_tensor(expected_y, candidate.detach())
                            and all(_admit_tensor(a, b) for a, b in zip(expected_grads, self.packed, strict=True))
                        )
                        if self.uses_fusions:
                            break
                        if getattr(fusion_scope, "advanced", False):
                            logger.warning("Mini dense candidate failed admission. Retrying BF16 projections")
                            fusion_scope.advanced = False
                        elif getattr(fusion_scope, "direct", False):
                            logger.warning("Mini direct dX failed admission. Retrying native grouped dX")
                            fusion_scope.direct = False
                        elif not fp8 and fusion_scope.narrow_to_adapters():
                            logger.warning("Mini trunk failed exact admission. Retrying only adapter projections")
                        else:
                            break
                        del candidate
                        clear_grads()
                    if self.uses_fusions:
                        profile = measure
                        expected_y = candidate.detach().clone()
                        expected_grads = self.packed
                    del candidate
                    if not self.uses_fusions:
                        logger.warning("Wave 5 fused trunk differed on the capture batch; graphing the eager trunk")
                if select_tapes is not None:
                    measured = profile.costs()
                    selection_start = time.perf_counter()
                    tapes, cache_bytes = select_tapes(measured)
                    logger.info(
                        "Mini reference and fused admission %.3fs, policy %.3fms, measured visits=%d",
                        selection_start - started,
                        1000 * (time.perf_counter() - selection_start),
                        len(profile.samples),
                    )
                    cache_dx = cache_bytes > 0
                if tapes is not None:
                    skip = reference_skip | {v for v, mode in tapes.items() if mode in ("full", "selective", "hybrid")}
                    memo = {v for v, mode in tapes.items() if mode in ("hybrid", "gate", "experts")}
                    memo_options["selective"] = {v for v, mode in tapes.items() if mode in ("hybrid", "selective")}
                    memo_options["tape_modes"] = tapes
                    selective = len(memo_options["selective"])
                if self.uses_fusions and getattr(fusion_scope, "direct", False) and self.transpose_plans:
                    self.transpose_plans = {}
                    cache_dx = False
                    logger.info("Mini FP8 input gradients read the forward bank directly")
                self.selective_visits = selective
                self.expert_visits = len(memo)
                self.tapes = tapes
                # Reentrant recomputation has already warmed grad-enabled kernels.
                # Compare the retained graph itself bit-for-bit with the admitted
                # checkpointed batch instead of running a third eager backward.
                if not torch.equal(before_cpu, torch.get_rng_state()) or not torch.equal(
                    before_cuda, torch.cuda.get_rng_state(example.device)
                ):
                    raise RuntimeError("stochastic trunk cannot use deterministic full-loop replay")
                clear_grads()
                self.cached_dx = cache_transposes(self.transpose_plans, budget=cache_bytes) if cache_dx else {}
                self.dispatch_counts = {}
                with ExitStack() as capture:
                    if self.uses_fusions:
                        counts = capture.enter_context(fusion_scope())
                        if counts is not None:
                            self.dispatch_counts = counts
                        if getattr(fusion_scope, "loop_gradients", ()):
                            capture.enter_context(
                                collect_loop_gradients(fusion_scope.loop_gradients, self.dispatch_counts)
                            )
                    if fp8:
                        # Even when trunk fusions fall back to eager operators, the
                        # two graphs must still capture all FP8 expert invocations.
                        for layer in layers:
                            mlp = layer.mlp
                            if getattr(mlp, "_inkling_w6_dispatches", None) is not self.dispatch_counts:
                                if "_inkling_w6_dispatches" in vars(mlp):
                                    capture.callback(
                                        setattr, mlp, "_inkling_w6_dispatches", mlp._inkling_w6_dispatches
                                    )
                                else:
                                    capture.callback(delattr, mlp, "_inkling_w6_dispatches")
                                mlp._inkling_w6_dispatches = self.dispatch_counts
                    seen = capture.enter_context(_visit_order(layers, skip, memo, **memo_options))
                    with torch.cuda.graph(self.fwd, stream=other):
                        y = body(self.x)
                    self.fwd.replay()
                    self.y = y.detach()
                    with scratch_leases(self.transpose_plans):
                        with (
                            torch.cuda.graph(self.bwd, pool=self.fwd.pool(), stream=other),
                            torch.autocast("cuda", enabled=False),
                            prefetch_backward(self.transpose_plans, self.cached_dx),
                        ):
                            y.backward(self.grad_y)
                            self._pack_grads()
                        self.bwd.replay()
                replay_matches = _same_bits
                if (
                    layout != self.grad_layout
                    or not replay_matches(expected_y, self.y)
                    or not all(replay_matches(a, b) for a, b in zip(expected_grads, self.packed, strict=True))
                ):
                    raise ReplayParityError("full-loop replay differed from eager output or gradients")
                _verify_visits(seen, skip)
                expected_fp8 = sum(selected[i] for phase in seen for i in phase) + selective if fp8 else 0
                if self.dispatch_counts.get("fp8_moe", 0) != expected_fp8:
                    raise RuntimeError(f"expected {expected_fp8} selected FP8 expert visits during capture")
                if fp8 and tapes is not None:
                    check_projection_counts(tapes, self.dispatch_counts)
                self.visit_counts = tuple(map(len, seen))
                logger.info("Mini admission and verified replay %.3fs", time.perf_counter() - started)
        finally:
            self.stream.wait_stream(other)
            self.x.grad = None
            for p, old in zip(self.params, saved, strict=True):
                p.grad = old

    def _pack_grads(self):
        roles = [self.x, *self.params]
        groups = {}
        self.grad_layout = [None] * len(roles)
        for i, leaf in enumerate(roles):
            if leaf.grad is not None:
                groups.setdefault(leaf.grad.dtype, []).append((i, leaf.grad))
        self.packed = []
        for tensors in groups.values():
            offset = 0
            for i, grad in tensors:
                self.grad_layout[i] = (len(self.packed), offset, grad.numel(), grad.shape)
                offset += grad.numel()
            self.packed.append(torch.cat([grad.reshape(-1) for _, grad in tensors]))

    def __call__(self, x):
        if (
            self.pending
            or x.device != self.x.device
            or x.dtype != self.x.dtype
            or x.shape != self.x.shape
            or x.requires_grad != self.x.requires_grad
            or not torch.is_grad_enabled()
            or torch.cuda.current_stream(x.device) != self.stream
        ):
            raise RuntimeError("graph requires matching input, stream and a completed previous backward")
        if any(p.grad is not None for p in self.params):
            # A reentrant layer can add to the same BF16 grad three times.
            # Adding a pre-summed microbatch once has a different rounding path.
            self.bypasses += 1
            return self.eager_body(x)
        return _Replay.apply(self, x, *self.params)


def check_projection_counts(tapes, counts):
    """Compare the operations actually enqueued against every virtual visit's tape."""
    gate = down = len(_VISITS)
    for visit in range(len(_VISITS)):
        mode = tapes.get(visit, "checkpoint")
        gate += mode in ("checkpoint", "selective")
        down += mode not in ("full", "experts")
    expected = {
        "fp8_gate_fwd": gate,
        "fp8_down_fwd": down,
        "fp8_gate_dx": len(_VISITS),
        "fp8_down_dx": len(_VISITS),
        "packed_persistent_mm": 0,
    }
    actual = {key: counts.get(key, 0) for key in expected}
    if actual != expected:
        raise ProjectionCacheError(f"expected projection calls {expected}, captured {actual}")


def _capture_unavailable(exc):
    return any(
        s in str(exc).lower()
        for s in (
            "operation not permitted when stream is capturing",
            "capture is underway",
            "operation failed due to a previous error during capture",
        )
    )


def capture_with_backoff(retain, build, *, allow_selective=False, cache_dx=False):
    """Prefer a full non-expert tape, then refine the ordinary retained-visit count.

    Keep only the winning plan indices during bisection. Concurrent graph pools
    would change the memory boundary that the next probe measures.
    """

    def reclaim():
        gc.collect()
        torch.cuda.empty_cache()

    def attempt(n, selective=0, cache=False):
        try:
            return build(n, selective, cache)
        except (torch.OutOfMemoryError, ProjectionCacheError, ReplayParityError) as exc:
            logger.warning(
                "Inkling capture retain=%d expert_regions=%d cached_dx=%s failed: %s", n, selective, cache, exc
            )
        # Release the traceback (and the graph it owned) before another probe.
        reclaim()
        return None

    def best_fit(lo, hi, plan):
        # Inclusive range of increasing memory demand. If a previously admitted
        # graph fails to rebuild, try successively cheaper plans down to the floor.
        best = None
        floor = lo
        while lo <= hi:
            mid = (lo + hi + 1) // 2
            graph = attempt(*plan(mid))
            if graph is None:
                hi = mid - 1
            elif mid == hi:
                return graph
            else:
                best = mid
                lo = mid + 1
                del graph
                reclaim()
        if best is not None:
            for index in range(best, floor - 1, -1):
                graph = attempt(*plan(index))
                if graph is not None:
                    return graph
        return None

    try:
        if cache_dx:
            graph = attempt(retain, cache=True)
            if graph is not None:
                return graph
        graph = attempt(retain)
        if graph is not None or retain == 0:
            return graph
        if allow_selective:
            graph = attempt(retain, 1)
            if graph is not None:
                return graph
            if retain > 1:
                # Test feasibility with the lightest full non-expert tape first.
                graph = attempt(retain, retain)
                if graph is not None:
                    if retain == 2:
                        return graph
                    del graph
                    reclaim()
                    graph = best_fit(0, retain - 2, lambda full: (retain, retain - full))
                    if graph is not None:
                        return graph
        return best_fit(0, retain - 1, lambda n: (n, 0))
    except RuntimeError as exc:
        if not _capture_unavailable(exc):
            raise
        logger.warning("Inkling stream capture unavailable: %s", exc)
    reclaim()
    return None
