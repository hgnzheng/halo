"""Score a complete vocabulary after TP exchange, retaining only the local logit gradient."""

from functools import lru_cache

import torch

from halo.env import env_flag
from halo.hardware import DeviceCapabilities


@lru_cache(maxsize=8)
def _quack_ce(device):
    if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return None
    if not DeviceCapabilities.probe(device).supports_sm90_wgmma:
        return None
    try:
        from quack.linear_cross_entropy import cross_entropy_fwd_out  # noqa: PLC0415 - optional CUDA backend
    except (ImportError, OSError):
        return None
    return cross_entropy_fwd_out


def _loss_and_grad(logits, labels, valid):
    if (kernel := _quack_ce(logits.device)) is not None:
        losses = logits.new_empty(len(labels), dtype=torch.float32)
        grad = torch.empty_like(logits)
        kernel(logits, labels, None, losses, None, grad, None, ignore_index=-100)
        return losses, grad
    # Reuse the FP32 log probabilities as the derivative, with one target per row.
    index = labels.masked_fill(~valid, 0).long()[:, None]
    scores = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    losses = -scores.gather(1, index).flatten().masked_fill_(~valid, 0)
    scores.exp_().scatter_add_(1, index, -torch.ones_like(losses[:, None]))
    return losses, scores.masked_fill_(~valid[:, None], 0).to(logits.dtype)


def score_rows(raw, labels, scale, cap, entropy_fn):
    # The exchange returns [peer, token, vocabulary]. Place each peer's
    # columns in the same row during scaling, without a separate transpose copy.
    if raw.ndim == 3:
        peers, rows, width = raw.shape
        scaled = raw.new_empty(rows, peers, width)
        torch.mul(raw.transpose(0, 1), scale, out=scaled)
        t = scaled.view(rows, -1).div_(cap).tanh_()
    else:
        t = ((raw * scale) / cap).tanh()
    logits = t * cap
    valid = labels.ne(-100)
    losses, grad = _loss_and_grad(logits, labels, valid)
    correct = ((logits.argmax(-1) == labels) & valid).sum()
    entropy = (entropy_fn(logits) * valid).float().sum()
    # Both inputs are private to this tile. Reuse the CE derivative for
    # the softcap adjoint before the peer-major write.
    torch.ops.aten.tanh_backward.grad_input(grad.mul_(cap), t, grad_input=grad)
    grad.div_(cap)
    if raw.ndim == 3:
        # Restore the peer-major send layout on the last BF16 multiplication.
        grad = torch.mul(grad.view(rows, peers, width).transpose(0, 1), scale, out=torch.empty_like(raw))
    else:
        grad.mul_(scale)
    return losses.sum(), correct, entropy, grad


class _ScoreGraph:
    """One fixed-size local tile. Neither FSDP weights nor NCCL calls enter capture."""

    def __init__(self):
        self.calls = 0
        self.graph = None

    def run(self, raw, labels, scale, cap, entropy_fn):
        self.calls += 1
        # Capture on the second full tile so a one-tile step warms up before decoder timing.
        if self.calls == 1:
            return score_rows(raw, labels, scale, cap, entropy_fn)
        if self.graph is None:
            self.x = torch.empty_like(raw)
            self.y = torch.empty_like(labels)
            side = torch.cuda.Stream(device=raw.device)
            current = torch.cuda.current_stream(raw.device)
            side.wait_stream(current)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side):
                graph.capture_begin()
                self.result = score_rows(self.x, self.y, scale, cap, entropy_fn)
                graph.capture_end()
            current.wait_stream(side)
            self.graph = graph
        self.x.copy_(raw)
        self.y.copy_(labels)
        self.graph.replay()
        # Later tiles overwrite the graph outputs before this tile's backward.
        return tuple(t.clone() for t in self.result)


@lru_cache(maxsize=2)
def _score_graph(device, stream, shape, dtype, target_dtype, scale, cap, entropy_fn):
    return _ScoreGraph()


def clear_score_cache():
    """Drop captured tiles and their backend choice at the end of a training run."""
    _score_graph.cache_clear()
    _quack_ce.cache_clear()


def score_or_replay(raw, labels, scale, cap, entropy_fn, graph):
    if graph and env_flag("HALO_MUSE_SCORE_GRAPH", True) and not torch.cuda.is_current_stream_capturing():
        cache = _score_graph(
            raw.device,
            torch.cuda.current_stream(raw.device).cuda_stream,
            raw.shape,
            raw.dtype,
            labels.dtype,
            scale,
            cap,
            entropy_fn,
        )
        result = cache.run(raw, labels, scale, cap, entropy_fn)
    else:
        result = score_rows(raw, labels, scale, cap, entropy_fn)
    return result


class Score(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, labels, scale, cap, entropy_fn, graph):
        result = score_or_replay(raw, labels, scale, cap, entropy_fn, graph)
        loss, correct, entropy, grad = result
        ctx.save_for_backward(grad)
        ctx.mark_non_differentiable(correct, entropy)
        return loss, correct, entropy

    @staticmethod
    def backward(ctx, dloss, _correct, _entropy):
        (grad,) = ctx.saved_tensors
        return grad * dloss, None, None, None, None, None
