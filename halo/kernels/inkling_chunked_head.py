"""Completion-only, token-chunked softcapped cross entropy for a frozen linear head.

Only labelled rows contribute to the SFT loss, accuracy and entropy. Project each
of those rows once. Compute its input gradient while the vocabulary tile is live.
The head is outside full-loop graph replay and can compact a different mask each step.
"""

import logging
from threading import Lock

import torch
import torch.nn.functional as F

from halo.kernels import inkling_head_tiles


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
        signature = (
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
                    inkling_head_tiles.tile_head(self.x, weight, self.y, vocab, cap, self.divisor)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=other):
                        self.dx, self.metrics = inkling_head_tiles.tile_head(
                            self.x, weight, self.y, vocab, cap, self.divisor
                        )
                stream.wait_stream(other)
                self.graph = graph
                self.signature = signature
                # Keep the graph's frozen storage alive even if a loader swaps parameter data.
                self.weight = weight.detach()
            self._scatter(x, y, divisor, index, dx, totals)
            return True
        except torch.OutOfMemoryError:
            logging.getLogger(__name__).warning("Insufficient memory for frozen head tile graph; using eager tiles")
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
        totals.add_(self.metrics)


def fixed_tiles(flat, weight, targets, vocab, cap, divisor, chunk):
    """Static workspace across all labels, including ignored rows. No host token count."""
    active = targets != -100
    torch._assert_async((~active | ((targets >= 0) & (targets < vocab))).all(), "target outside unpadded vocabulary")
    count = active.sum()
    den = count.float() if divisor is None else divisor
    dx = torch.empty_like(flat)
    totals = flat.new_zeros(3, dtype=torch.float32)
    for start in range(0, flat.size(0), chunk):
        part = slice(start, start + chunk)
        grad, values = inkling_head_tiles.tile_head(flat[part], weight, targets[part], vocab, cap, den)
        dx[part].copy_(grad)
        totals.add_(values)
    return dx, torch.stack((totals[0] / den, totals[1] / count.clamp_min(1), totals[2]))


class FrozenHeadGraph:
    """Replay forward, metrics and the unit-loss hidden adjoint in a single graph."""

    def __init__(self):
        self.signature = None

    def run(self, flat, weight, targets, vocab, cap, divisor, chunk):
        stream = torch.cuda.current_stream(flat.device)
        key = (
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


class _ChunkedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, vocab, cap, num_items, chunk, replay, rows):
        flat = hidden.reshape(-1, hidden.size(-1))
        targets = targets.to(hidden.device).reshape(-1)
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
        indices = (targets != -100).nonzero().flatten() if rows is None else rows.indices().to(hidden.device)
        tokens = indices.numel()
        targets = targets.index_select(0, indices)
        divisor = tokens if num_items is None else num_items
        totals = hidden.new_zeros(3, dtype=torch.float32)
        fused = hidden.is_cuda and cap <= 40
        if torch.is_tensor(divisor):
            divisor = divisor.to(device=hidden.device, dtype=torch.float32, non_blocking=True).reshape(())
        elif fused:
            divisor = hidden.new_full((), divisor, dtype=torch.float32)
        if fused:
            torch._assert_async(((targets >= 0) & (targets < vocab)).all(), "target outside unpadded vocabulary")

        dx = torch.zeros_like(flat)
        for start in range(0, tokens, chunk):
            index = indices.narrow(0, start, min(tokens - start, chunk))
            y = targets.narrow(0, start, len(index))
            if fused:
                if replay is not None and replay.project(
                    flat, weight, y, vocab, cap, divisor, chunk, index, dx, totals
                ):
                    continue
                x = flat.index_select(0, index)
                grad, metrics = inkling_head_tiles.tile_head(x, weight, y, vocab, cap, divisor)
                dx.index_copy_(0, index, grad)
                totals.add_(metrics)
                continue
            # Include the padded columns in the GEMM so its output dimension is aligned.
            # Their adjoints are zero because they are sliced away before the reductions.
            with torch.enable_grad():
                x = flat.index_select(0, index).detach().requires_grad_()
                logits = F.linear(x, weight)[:, :vocab].float()
                capped = (logits / cap).tanh() * cap
                logp = F.log_softmax(capped, dim=-1)
                nll = F.nll_loss(logp, y, reduction="sum")
                (grad,) = torch.autograd.grad(nll / divisor, x)
            dx.index_copy_(0, index, grad)
            totals[0] += nll.detach()
            totals[1] += (capped.argmax(-1) == y).sum()
            totals[2] -= (logp.exp() * logp).sum()
            del x, logits, capped, logp, nll, grad
        loss = totals[0] / divisor
        accuracy = totals[1] / max(1, tokens)
        entropy = totals[2]
        ctx.mark_non_differentiable(accuracy, entropy)
        ctx.save_for_backward(dx.view_as(hidden))
        return loss, accuracy, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream, _accuracy, _entropy):
        (dx,) = ctx.saved_tensors
        return dx * upstream, None, None, None, None, None, None, None, None


def chunked_head(hidden, weight, targets, vocab, cap, num_items=None, chunk=128, replay=None, rows=None):
    """Return mean (or externally normalized) loss, token accuracy, and summed entropy."""
    if weight.requires_grad or weight.ndim != 2 or hidden.size(-1) != weight.size(1):
        raise ValueError("expected a matching frozen linear weight")
    if targets.shape != hidden.shape[:-1] or targets.dtype != torch.long:
        raise ValueError("expected one aligned int64 target per hidden row")
    if not 0 < vocab <= weight.size(0) or cap <= 0 or chunk <= 0:
        raise ValueError("invalid vocabulary, logit cap or chunk size")
    return _ChunkedHead.apply(hidden, weight, targets, vocab, cap, num_items, chunk, replay, rows)
