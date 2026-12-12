"""Hopper gated chunk backward backends: two-pass IEEE Triton and the torch reference."""

import torch
import triton
from fla.backends import BaseBackend, register
from fla.ops.common import chunk_o as fla_chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend
from fla.ops.utils import prepare_chunk_indices

from halo.env import env_flag
from halo.kernels.gated_delta_backward_triton import (
    gated_bwd_dk_dg,
    gated_bwd_dk_dg_bf16,
    gated_bwd_dq_dw_scores,
    gated_bwd_dq_dw_scores_bf16,
)
from halo.kernels.gdn_chunk import rectangular_backward, rectangular_layout
from halo.runtime.device_caps import BF16_TARGETS, capability

# Chunks per slice: bounds the fp32 transients (per value head, two [K, V] states and four [BT, K|V] tiles a chunk).
_CHUNKS_PER_SLICE = 64


def uses_torch_gated_backward() -> bool:
    """Whether fla refuses its Triton kernel for a gated ``chunk_bwd_dqkwg`` in this process, read off the flags its own
    check reads: fla evaluates them once at import, on device 0."""
    return fla_chunk_o.IS_NVIDIA_HOPPER and fla_chunk_o.TRITON_ABOVE_3_4_0 and not fla_chunk_o.TRITON_ABOVE_3_7_1


def _chunk_layout(
    batch: int,
    length: int,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(token index into the flattened ``[B * T]`` rows, validity), each ``[chunks, BT]``, chunks in fla's state
    order: row-major over (batch, chunk), or ``chunk_indices`` order over the ``cu_seqlens`` segments."""
    offsets = torch.arange(chunk_size, device=device)
    if cu_seqlens is None:
        starts = torch.arange(0, length, chunk_size, device=device)
        rows = torch.arange(batch, device=device)[:, None] * length + starts[None, :]
        ends = (rows - starts[None, :] + length).flatten()
        starts = rows.flatten()
    else:
        if chunk_indices is None:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            counts = (lengths + chunk_size - 1) // chunk_size
            segments = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
            first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
            chunk_indices = torch.stack((segments, torch.arange(len(segments), device=device) - first), dim=1)
        segment, chunk = chunk_indices[:, 0].long(), chunk_indices[:, 1].long()
        starts = cu_seqlens[segment].long() + chunk * chunk_size
        ends = cu_seqlens[segment + 1].long()
    index = starts[:, None] + offsets[None, :]
    valid = index < ends[:, None]
    return index.clamp(max=batch * length - 1), valid


def chunk_bwd_dqkwg_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """fla's gated ``chunk_bwd_kernel_dqkwg`` in torch: returns ``(dq, dk, dw, dg)`` as fla's ``chunk_bwd_dqkwg`` does,
    with the kernel's casts (``h`` to the input dtype in its matmuls, the intra-chunk score gradient to ``k``'s dtype)
    and fp32 accumulation (the input's precision when wider), with autocast off as in the kernel. Raises without ``g``
    or with ``g_gamma``, which the verifier leaves to fla."""
    if g is None or g_gamma is not None:
        raise ValueError("chunk_bwd_dqkwg_torch implements the per-token gate only: g set, g_gamma None")
    batch, length, heads, key_dim = k.shape
    value_heads = v.shape[2]
    group = value_heads // heads
    scale = key_dim**-0.5 if scale is None else scale
    index, valid = _chunk_layout(batch, length, chunk_size, cu_seqlens, chunk_indices, q.device)
    states = h.reshape(-1, value_heads, *h.shape[-2:])
    state_grads = dh.reshape(-1, value_heads, *dh.shape[-2:])

    dq = q.new_zeros(batch * length, value_heads, key_dim)
    dk = k.new_zeros(batch * length, value_heads, key_dim)
    dw = None if w is None else w.new_zeros(batch * length, value_heads, key_dim)
    dg = torch.zeros(batch * length, value_heads, dtype=torch.promote_types(g.dtype, torch.float32), device=g.device)
    flat = {
        "q": q.reshape(batch * length, heads, key_dim),
        "k": k.reshape(batch * length, heads, key_dim),
        "v": v.reshape(batch * length, value_heads, -1),
        "do": do.reshape(batch * length, value_heads, -1),
        "g": g.reshape(batch * length, value_heads),
    }
    if dv is not None:
        flat["dv"] = dv.reshape(batch * length, value_heads, -1)

    # fla's backward restores the forward's autocast, which would round every matmul below to its dtype.
    with torch.autocast(q.device.type, enabled=False):
        for start in range(0, index.shape[0], _CHUNKS_PER_SLICE):
            rows, mask = index[start : start + _CHUNKS_PER_SLICE], valid[start : start + _CHUNKS_PER_SLICE]
            result = _chunk_bwd_slice(
                flat,
                states[start : start + _CHUNKS_PER_SLICE],
                state_grads[start : start + _CHUNKS_PER_SLICE],
                rows,
                mask,
                group,
                scale,
                state_v_first,
                torch.promote_types(q.dtype, torch.float32),
            )
            targets = rows[mask]
            dq[targets] = result["dq"][mask].to(dq.dtype)
            dk[targets] = result["dk"][mask].to(dk.dtype)
            dg[targets] = result["dg"][mask]
            if dw is not None:
                dw[targets] = result["dw"][mask].to(dw.dtype)

        dq = dq.view(batch, length, value_heads, key_dim)
        dk = dk.view(batch, length, value_heads, key_dim)
        if group != 1:
            dq = dq.view(batch, length, heads, group, key_dim).sum(3)
            dk = dk.view(batch, length, heads, group, key_dim).sum(3)
    return dq, dk, None if dw is None else dw.view_as(w), dg.view_as(g)


def _chunk_bwd_slice(flat, states, state_grads, rows, mask, group, scale, state_v_first, compute) -> dict:
    """One slice of chunks, computed ``[chunks, HV, BT, ...]`` in ``compute`` (fp32 or wider) and returned
    ``[chunks, BT, HV, ...]``; rows past a chunk's end are zero."""

    def gather(name: str, repeat: int = 1, cast: torch.dtype | None = None) -> torch.Tensor:
        tiles = flat[name][rows]
        tiles = tiles.masked_fill(~mask.view(*mask.shape, *([1] * (tiles.dim() - 2))), 0)
        if cast is not None:
            tiles = tiles.to(cast)
        return tiles.repeat_interleave(repeat, dim=2).transpose(1, 2).to(compute)

    def transposed_state(state: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``[chunks, HV, V, K]`` rounded to ``dtype``, as the kernel casts a state before each matmul."""
        return (state if state_v_first else state.transpose(-1, -2)).to(dtype).to(compute)

    q, k = gather("q", group), gather("k", group)
    v, do, g = gather("v"), gather("do"), gather("g")
    value_dtype, k_dtype = flat["v"].dtype, flat["k"].dtype
    last = (mask.sum(1) - 1).view(-1, 1, 1).expand(-1, g.shape[1], 1)
    g_last = g.gather(2, last)

    dg_last = (states.to(compute) * state_grads.to(compute)).sum((-2, -1)) * torch.exp2(g_last.squeeze(2))
    dq = do @ transposed_state(states, flat["do"].dtype) * torch.exp2(g)[..., None] * scale
    dk = v @ transposed_state(state_grads, value_dtype) * torch.exp2(g_last - g)[..., None]
    dg_last = dg_last + (dk * k).sum((-2, -1))

    causal = torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device).tril()
    # Validity too: a padding row's zeroed gate against a strongly decayed one overflows exp2.
    scores_mask = causal & mask[:, None, :, None] & mask[:, None, None, :]
    scores = do @ v.transpose(-1, -2)
    scores = torch.where(scores_mask, scores * torch.exp2(g[..., :, None] - g[..., None, :]), 0) * scale
    scores = scores.to(k_dtype).to(compute)
    dq = dq + scores @ k
    dk = dk + scores.transpose(-1, -2) @ q

    dg = ((dq * q).sum(-1) - (dk * k).sum(-1)).scatter_add(2, last, dg_last[..., None])
    result = {"dq": dq.transpose(1, 2), "dk": dk.transpose(1, 2), "dg": dg.transpose(1, 2)}
    if "dv" in flat:
        dv = gather("dv", cast=value_dtype)
        result["dw"] = -(dv @ transposed_state(states, value_dtype)).transpose(1, 2)
    return result


def chunk_bwd_dqkwg_triton(
    q,
    k,
    v,
    do,
    h,
    dh,
    w=None,
    g=None,
    g_gamma=None,
    dv=None,
    scale=None,
    state_v_first=False,
    cu_seqlens=None,
    chunk_size=64,
    chunk_indices=None,
):
    """Two-pass IEEE fp32 backward with the reference's casts; unsupported precision uses torch.

    Compiler errors propagate. HALO_TRITON_GATED_BWD=0 disables registry selection.
    """
    if g is None or g_gamma is not None:
        raise ValueError("chunk_bwd_dqkwg_triton implements the per-token gate only: g set, g_gamma None")
    tensors = (q, k, v, do, h, dh, w, g, dv)
    if (
        q.device.type != "cuda"
        or any(t is not None and t.dtype == torch.float64 for t in tensors)
        or chunk_size < 16
        or chunk_size & (chunk_size - 1)
    ):
        return chunk_bwd_dqkwg_torch(
            q,
            k,
            v,
            do,
            h,
            dh,
            w,
            g,
            g_gamma,
            dv,
            scale,
            state_v_first,
            cu_seqlens,
            chunk_size,
            chunk_indices,
        )
    if w is not None and dv is None:
        raise ValueError("dw requires dv when w is supplied")
    batch, length, heads, key_dim = k.shape
    value_heads, value_dim = v.shape[2:]
    if value_heads % heads:
        raise ValueError("value head count must be divisible by query head count")
    q, k, v, do, h, dh, g = (t.contiguous() for t in (q, k, v, do, h, dh, g))
    dv = None if dv is None else dv.contiguous()
    if cu_seqlens is not None:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        cu_seqlens = cu_seqlens.to(device=q.device).contiguous()
        chunk_indices = chunk_indices.to(device=q.device).contiguous()
        chunks = chunk_indices.shape[0]
    else:
        chunks = batch * triton.cdiv(length, chunk_size)
    if (
        env_flag("HALO_OPT_HF_GDN_TILED")
        and env_flag("HALO_TRITON_GATED_BWD_BF16", True)
        and capability(q.device) in BF16_TARGETS
    ):
        args = (q, k, v, do, h, dh, w, g, dv, scale, state_v_first, cu_seqlens, chunk_size, chunk_indices)
        if rectangular_layout(*args):
            return rectangular_backward(*args)
    # Every (token, value head) has exactly one writer on the rectangular grid.
    # Keep zero initialization on packed layouts and for unfamiliar output shapes.
    grad_shape = (batch, length, value_heads, key_dim)
    direct = (
        cu_seqlens is None and chunks > 0 and g.shape == grad_shape[:-1]
        and (w is None or w.shape == grad_shape) and env_flag("HALO_OPT_GDN_DIRECT_WRITE", True)
    )
    dq = q.new_empty(grad_shape) if direct else q.new_zeros(grad_shape)
    dk = k.new_empty(grad_shape) if direct else k.new_zeros(grad_shape)
    dw = None if w is None else (w.new_empty(w.shape) if direct else w.new_zeros(w.shape))
    gate_alloc = torch.empty_like if direct else torch.zeros_like
    dg = gate_alloc(g, dtype=torch.promote_types(g.dtype, torch.float32))
    if chunks:
        use_bf16_mma = env_flag("HALO_TRITON_GATED_BWD_BF16", True) and q.dtype == torch.bfloat16
        # A BF16 program keeps one rounded score tile regardless of grid size.
        # The split implementation would allocate both scores and dGq for the whole grid.
        fuse = (
            env_flag("HALO_OPT_GDN_FUSED_BACKWARD", True)
            and cu_seqlens is None
            and (
                use_bf16_mma
                or chunks * value_heads * chunk_size**2 * 2
                <= (8 if env_flag("HALO_OPT_GDN_FUSED_BACKWARD_2K") else 4) << 20
            )
            and (heads, value_heads, key_dim, value_dim, chunk_size) == (16, 32, 128, 128, 64)
            and q.dtype == k.dtype == v.dtype == do.dtype == torch.bfloat16
            and capability(q.device) in BF16_TARGETS
        )
        scores = None if fuse else k.new_empty(chunks, value_heads, chunk_size, chunk_size)
        dgq = None if fuse else torch.empty_like(g, dtype=torch.float32)
        grid = (chunks, value_heads)
        k_dq = gated_bwd_dq_dw_scores_bf16 if use_bf16_mma else gated_bwd_dq_dw_scores
        k_dk = gated_bwd_dk_dg_bf16 if use_bf16_mma else gated_bwd_dk_dg
        # T only locates a chunk and masks its final rows. For whole chunks,
        # row c * BT is independent of the sequence boundary. Share one binary.
        whole = fuse and use_bf16_mma and length % chunk_size == 0
        common = {
            "T": chunk_size if whole else length,
            "H": heads,
            "HV": value_heads,
            "K": key_dim,
            "V": value_dim,
            "BT": chunk_size,
            "BK": 16 if use_bf16_mma else max(16, triton.next_power_of_2(key_dim)),
            "VF": state_v_first,
            "VARLEN": cu_seqlens is not None,
            # num_warps=2 under BF16 prevents Hopper WGMMA (FLA #640) while using MMAv2 Tensor Cores.
            "num_warps": 2 if use_bf16_mma else 4,
            "num_stages": 1 if use_bf16_mma else 2,
            "enable_fp_fusion": False,
        }
        with torch.autocast(q.device.type, enabled=False):
            k_dq[grid](
                q,
                k,
                v,
                do,
                h,
                dv,
                g,
                cu_seqlens,
                chunk_indices,
                dq,
                dw,
                scores,
                dgq,
                SCALE=key_dim**-0.5 if scale is None else scale,
                USE_DW=w is not None,
                Dh=dh if fuse else None,
                Dk=dk if fuse else None,
                Dg=dg if fuse else None,
                **common,
            )
            if not fuse:
                k_dk[grid](q, k, v, h, dh, g, cu_seqlens, chunk_indices, scores, dgq, dk, dg, **common)
    if value_heads != heads:
        dq = dq.view(batch, length, heads, value_heads // heads, key_dim).sum(3)
        dk = dk.view(batch, length, heads, value_heads // heads, key_dim).sum(3)
    return dq, dk, dw, dg


class TritonHopperGatedBackwardBackend(BaseBackend):
    """IEEE fp32 two-pass backend for gated calls refused by FLA on Hopper."""

    backend_type = "halo_triton_hopper"
    priority = CommonTileLangBackend.priority + 1

    def chunk_bwd_dqkwg_verifier(self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, **kwargs):
        if not env_flag("HALO_TRITON_GATED_BWD", True):
            return False, "HALO_TRITON_GATED_BWD is disabled"
        if g is None or g_gamma is not None or not uses_torch_gated_backward():
            return False, "only gated calls refused by FLA on Hopper are covered"
        if q.device.type != "cuda" or any(t.dtype == torch.float64 for t in (q, k, v, do, h, dh, g)):
            return False, "IEEE fp32 Triton path requires CUDA inputs of at most fp32 precision"
        return True, None

    chunk_bwd_dqkwg = staticmethod(chunk_bwd_dqkwg_triton)


class TorchGatedBackwardBackend(BaseBackend):
    """fla backend for ``chunk_bwd_dqkwg``: the torch implementation, after fla's TileLang backend in priority."""

    backend_type = "halo_torch"
    priority = CommonTileLangBackend.priority + 2

    def chunk_bwd_dqkwg_verifier(self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, **kwargs):
        """Accepts the gated calls fla refuses, by fla's flags (device 0); a call with ``g_gamma`` too stays fla's."""
        if g is None or g_gamma is not None:
            return False, "the torch backward covers the per-token gate only"
        if not uses_torch_gated_backward():
            return False, "fla runs its Triton kernel on this device and Triton release"
        return True, None

    chunk_bwd_dqkwg = staticmethod(chunk_bwd_dqkwg_torch)


def register_torch_gated_backward() -> None:
    """Idempotent: fla's ``common`` registry keys a backend by its type."""
    register("common")(TritonHopperGatedBackwardBackend)
    register("common")(TorchGatedBackwardBackend)
