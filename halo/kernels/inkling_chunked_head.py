"""Completion-only, token-chunked softcapped cross entropy for a frozen linear head.

The head runs outside decoder replay so each step can use a different label mask.
"""

import logging
from threading import Lock

import torch
import torch.nn.functional as F

from halo.kernels import inkling_head_tiles, inkling_mini
from halo.kernels.inkling_retention import is_capture_unavailable

logger = logging.getLogger(__name__)


def _torch_tile(x, weight, targets, vocab, cap, divisor, upstream=None):
    """Keep the dense head's FP32 softcap, log-softmax and adjoint, one row tile at a time."""
    with torch.enable_grad():
        x = x.detach().requires_grad_()
        logits = F.linear(x, weight) if weight is not None else x
        capped = (logits[:, :vocab].float() / cap).tanh() * cap
        del logits
        logp = F.log_softmax(capped, dim=-1)
        nll = F.nll_loss(logp, targets, reduction="none")
    correct = capped.argmax(-1) == targets
    del capped
    entropy = -logp.detach().exp().mul_(logp.detach()).sum(-1)
    del logp
    entropy.masked_fill_(targets == -100, 0)
    scale = nll.new_ones(()) if upstream is None else upstream
    (grad,) = torch.autograd.grad(nll, x, (scale / divisor).expand_as(nll))
    return grad, torch.stack((nll.detach(), correct, entropy), dim=-1)


def _projection(x, cap):
    opts = inkling_mini.options
    if x.is_cuda and cap <= 40 and (opts.fp8_moe or opts.quack_head):
        return inkling_head_tiles.tile_head
    return _torch_tile


def _summary(totals, targets, count, den):
    if totals.ndim == 2:
        # Preserve the dense NLL summation order even when ignored rows span chunks.
        # A single column suffices because the target log probabilities are known.
        classes = torch.zeros_like(targets).masked_fill_(targets == -100, -100)
        nll = F.nll_loss(-totals[:, :1], classes, reduction="sum")
        totals = torch.stack((nll, totals[:, 1].sum(), totals[:, 2].sum()))
    count = count.clamp_min(1) if torch.is_tensor(count) else max(count, 1)
    return torch.stack((totals[0] / den, totals[1] / count, totals[2]))


class LabelRows:
    """Queue the label count before the decoder so reading it need not wait for the decoder."""

    def __init__(self, targets):
        live = targets.reshape(-1) != -100
        self.count = torch.empty((), dtype=torch.long, device="cpu", pin_memory=live.is_cuda)
        self.count.copy_(live.sum(), non_blocking=True)
        self.ready = None
        if live.is_cuda:
            self.ready = torch.cuda.current_stream(live.device).record_event()
        # The allocation size cannot depend on the pending host count.
        self.rows = torch.nonzero_static(live, size=live.numel()).flatten()

    def indices(self):
        if self.ready is not None:
            self.ready.synchronize()
        return self.rows[: int(self.count)]


class HeadTileReplay:
    """One graph per frozen head. All chunks use the same logit workspace on one stream."""

    def __init__(self):
        self.lock = Lock()
        self.signature = None
        self.graph = None
        self.failed = None

    def project(self, x, weight, y, vocab, cap, divisor, chunk, index, dx, totals):
        """Gather into the static input and consume both graph outputs before unlocking."""
        stream = torch.cuda.current_stream(x.device)
        project = _projection(x, cap)
        signature = (
            project,
            weight.data_ptr(),
            weight._version,
            weight.shape,
            weight.stride(),
            weight.dtype,
            x.dtype,
            x.device,
            vocab,
            cap,
            chunk,
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            stream,
        )
        if self.failed == signature or torch.cuda.is_current_stream_capturing() or not self.lock.acquire(False):
            return False
        graph = None
        try:
            if self.signature is not None and self.signature[-1] != stream:
                return False
            if self.signature != signature:
                self.dx = self.metrics = self.weight = None
                self.graph = None
                self.signature = None
                self.x = x.new_zeros((chunk, x.size(1)))
                self.y = y.new_full((chunk,), -100)
                self.divisor = divisor.new_ones(())
                other = torch.cuda.Stream(device=x.device)
                other.wait_stream(stream)
                with (
                    torch.cuda.stream(other),
                    torch.autocast(
                        "cuda",
                        enabled=torch.is_autocast_enabled("cuda"),
                        dtype=torch.get_autocast_dtype("cuda"),
                        cache_enabled=False,
                    ),
                ):
                    # Warm the fixed-size GEMMs and JIT kernels before stream capture.
                    project(self.x, weight, self.y, vocab, cap, self.divisor)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=other):
                        self.dx, self.metrics = project(self.x, weight, self.y, vocab, cap, self.divisor)
                stream.wait_stream(other)
                self.graph = graph
                self.signature = signature
                # Keep the graph's frozen storage alive even if a loader swaps parameter data.
                self.weight = weight.detach()
            self._scatter(x, y, divisor, index, dx, totals)
            return True
        except RuntimeError as exc:
            if not isinstance(exc, torch.OutOfMemoryError) and not is_capture_unavailable(exc):
                raise
            logger.warning("Frozen head graph unavailable. Running eager tiles. %s", exc)
            self.graph = self.signature = self.dx = self.metrics = self.weight = None
            self.x = self.y = self.divisor = graph = None
            self.failed = signature
            return False
        finally:
            self.lock.release()

    def _scatter(self, flat, labels, divisor, index, dx, totals):
        rows = len(index)
        torch.index_select(flat, 0, index, out=self.x[:rows])
        self.y[:rows].copy_(labels)
        if rows < len(self.y):
            self.y[rows:].fill_(-100)
        self.divisor.copy_(divisor)
        self.graph.replay()
        dx.index_copy_(0, index, self.dx[:rows])
        if totals.ndim == 2:
            totals.index_copy_(0, index, self.metrics[:rows])
        else:
            totals.add_(self.metrics)


def fixed_tiles(flat, weight, targets, vocab, cap, divisor, chunk):
    """Static workspace across all labels, including ignored rows. No host token count."""
    active = targets != -100
    torch._assert_async((~active | ((targets >= 0) & (targets < vocab))).all(), "target outside unpadded vocabulary")
    count = active.sum()
    den = count.float() if divisor is None else divisor
    dx = torch.empty_like(flat)
    project = _projection(flat, cap)
    totals = flat.new_zeros((len(flat), 3) if project is _torch_tile else 3, dtype=torch.float32)
    for start in range(0, flat.size(0), chunk):
        part = slice(start, start + chunk)
        grad, values = project(flat[part], weight, targets[part], vocab, cap, den)
        dx[part].copy_(grad)
        if totals.ndim == 2:
            totals[part].copy_(values)
        else:
            totals.add_(values)
    return dx, _summary(totals, targets, count, den)


class FrozenHeadGraph:
    """Replay forward, metrics and the unit-loss hidden adjoint in a single graph."""

    def __init__(self):
        self.signature = None

    def run(self, flat, weight, targets, vocab, cap, divisor, chunk):
        stream = torch.cuda.current_stream(flat.device)
        key = (
            _projection(flat, cap),
            flat.shape,
            flat.dtype,
            targets.dtype,
            weight.data_ptr(),
            weight._version,
            weight.shape,
            weight.stride(),
            weight.dtype,
            vocab,
            cap,
            divisor is None,
            chunk,
            stream,
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
        )
        if self.signature != key:
            if self.signature is not None and stream != self.stream:
                raise RuntimeError("Mini head changed replay streams")
            self.graph = self.signature = None
            self.stream = stream
            self.weight = weight.detach()
            self.x = flat.contiguous().clone()
            self.y = targets.contiguous().clone()
            self.divisor = None if divisor is None else divisor.clone()
            args = self.x, self.weight, self.y, vocab, cap, self.divisor, chunk
            other = torch.cuda.Stream(device=flat.device)
            other.wait_stream(stream)
            with torch.cuda.stream(other):
                fixed_tiles(*args)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=other):
                    self.dx, self.metrics = fixed_tiles(*args)
            stream.wait_stream(other)
            self.graph, self.signature = graph, key
        else:
            self.x.copy_(flat)
            self.y.copy_(targets)
            if divisor is not None:
                self.divisor.copy_(divisor)
        self.graph.replay()
        return self.dx.clone(), self.metrics.clone()


def _cpu_bf16_tiles(flat, weight, targets, vocab, cap, num_items, chunk, upstream=None):
    count = targets.ne(-100).sum()
    divisor = count.float() if num_items is None else num_items
    buffer = F.linear(flat, weight)
    totals = flat.new_empty((len(flat), 3), dtype=torch.float32)
    for rows, labels, metrics in zip(buffer.split(chunk), targets.split(chunk), totals.split(chunk), strict=True):
        grad, values = _torch_tile(rows, None, labels, vocab, cap, divisor, upstream)
        rows.copy_(grad)
        metrics.copy_(values)
    return buffer @ weight, _summary(totals, targets, count, divisor)


class _ChunkedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, vocab, cap, num_items, chunk, replay, rows):
        flat = hidden.reshape(-1, hidden.size(-1))
        targets = targets.to(hidden.device).reshape(-1)
        if hidden.device.type == "cpu" and hidden.dtype == torch.bfloat16:
            # CPU BF16 GEMM can change its reduction order with the row count.
            # Preserve both matrix shapes and reuse the projection for its gradient.
            ctx.spec = vocab, cap, num_items, chunk
            dx, metrics = _cpu_bf16_tiles(flat, weight, targets, *ctx.spec)
            loss, accuracy, entropy = metrics.unbind()
            ctx.mark_non_differentiable(accuracy, entropy)
            ctx.save_for_backward(dx.view_as(hidden), flat, weight, targets)
            return loss, accuracy, entropy
        if isinstance(replay, FrozenHeadGraph) and hidden.is_cuda:
            den = num_items
            if den is not None:
                den = torch.as_tensor(den, dtype=torch.float32, device=hidden.device).reshape(())
            project = fixed_tiles if torch.cuda.is_current_stream_capturing() else replay.run
            dx, metrics = project(flat, weight, targets, vocab, cap, den, chunk)
            loss, accuracy, entropy = metrics.unbind()
            ctx.mark_non_differentiable(accuracy, entropy)
            ctx.save_for_backward(dx.view_as(hidden))
            return loss, accuracy, entropy
        if rows is None:
            rows = LabelRows(targets)
        indices = rows.indices().to(hidden.device)
        tokens = indices.numel()
        labels = targets.index_select(0, indices)
        divisor = tokens if num_items is None else num_items
        project = _projection(flat, cap)
        totals = hidden.new_zeros((len(flat), 3) if project is _torch_tile else 3, dtype=torch.float32)
        if torch.is_tensor(divisor):
            divisor = divisor.to(device=hidden.device, dtype=torch.float32, non_blocking=True).reshape(())
        else:
            divisor = hidden.new_full((), divisor, dtype=torch.float32)
        if hidden.is_cuda:
            torch._assert_async(((labels >= 0) & (labels < vocab)).all(), "target outside unpadded vocabulary")

        dx = torch.zeros_like(flat)
        for start in range(0, tokens, chunk):
            index = indices.narrow(0, start, min(tokens - start, chunk))
            y = labels.narrow(0, start, len(index))
            if (
                hidden.is_cuda
                and replay is not None
                and replay.project(flat, weight, y, vocab, cap, divisor, chunk, index, dx, totals)
            ):
                continue
            grad, metrics = project(flat.index_select(0, index), weight, y, vocab, cap, divisor)
            dx.index_copy_(0, index, grad)
            if totals.ndim == 2:
                totals.index_copy_(0, index, metrics)
            else:
                totals.add_(metrics)
        loss, accuracy, entropy = _summary(totals, targets, tokens, divisor).unbind()
        ctx.mark_non_differentiable(accuracy, entropy)
        ctx.save_for_backward(dx.view_as(hidden))
        return loss, accuracy, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream, _accuracy, _entropy):
        dx, *inputs = ctx.saved_tensors
        if inputs and upstream != 1:
            # Apply an external scale before BF16 rounding.
            scaled, _ = _cpu_bf16_tiles(*inputs, *ctx.spec, upstream)
            dx = scaled.view_as(dx)
        else:
            dx = dx * upstream
        return dx, None, None, None, None, None, None, None, None


def chunked_head(hidden, weight, targets, vocab, cap, num_items=None, chunk=128, replay=None, rows=None):
    """Return mean or externally normalized loss, accuracy and summed entropy.

    CUDA tiles both projection and loss. CPU BF16 keeps one full low-precision
    projection buffer so the forward and backward matrix orders match the dense head.
    """
    if weight.requires_grad or weight.ndim != 2 or hidden.size(-1) != weight.size(1):
        raise ValueError("expected a matching frozen linear weight")
    if targets.shape != hidden.shape[:-1] or targets.dtype != torch.long:
        raise ValueError("expected one aligned int64 target per hidden row")
    if not 0 < vocab <= weight.size(0) or cap <= 0 or chunk <= 0:
        raise ValueError("invalid vocabulary, logit cap or chunk size")
    return _ChunkedHead.apply(hidden, weight, targets, vocab, cap, num_items, chunk, replay, rows)
