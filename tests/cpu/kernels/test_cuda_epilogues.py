"""Run the CUDA source's scalar operations on CPU with serial substitutes for warp collectives."""

import ctypes
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.cuda_nvrtc import admission, mamba, moe, runtime
from halo.kernels.nemotron_mamba import ProjectionConv

_SOURCE = r"""
#include "moe.cu"
#include "mamba.cu"
extern "C" void choose(const float* scores, const float* bias, I* ids, float* gates, int n) {
    for(int i=0; i<n; i++) top6(scores+128*i,bias,ids+6*i,gates+6*i,0);
}
extern "C" void pointwise(const BF* x, const BF* dy, BF* y, BF* dx, int n) {
    for(int i=0; i<n; i++){
        y[i]=pack(activation(read(x[i])));
        dx[i]=pack(adjoint(read(x[i]),read(dy[i])));
    }
}
extern "C" void causal(const BF* x, const BF* w, const BF* b, const int* ids, const BF* dy, BF* y,
                        BF* dx, float* sums, int length, int width) {
    for(int c=0;c<width;c++) {
        for(int r=0;r<length;r++) {
            float taps[4];
            float a=pre(x+r*stride+c,w+c*4,b[c],ids+r,r,taps);
            y[r*channels+c]=pack(silu(a));
        }
        for(int j=0;j<length;j+=chunk)
            channel_grad(x+c,w+c*4,b[c],ids,dy+c,channels,dx+c,sums+(j/chunk)*5*channels+c,
                         length,j,j+chunk<length?j+chunk:length);
    }
}
extern "C" void deinterleave(const BF* input, BF* x, BF* key, BF* query, int rows) {
    for(int r=0; r<rows; r++)
        for(int c=0; c<channels; c++)
            *scan_channel(x,key,query,r,c)=input[r*channels+c];
}
extern "C" void rms(const float* x,const BF* z,const float* w,const BF* dy,BF* y,float* dx,BF* dz,float* dw) {
    float v[512], sum=0, dot=0;
    for(int i=0; i<512; ++i) {
        v[i]=x[i]*silu(read(z[i]));
        sum+=v[i]*v[i];
        dot+=v[i]*read(dy[i])*w[i];
    }
    float inv=1.f/sqrtf(sum/512.f+1.e-5f);
    for(int i=0; i<512; ++i) {
        float dv=rms_grad(read(dy[i])*w[i],v[i],inv,dot);
        y[i]=pack(v[i]*inv*w[i]);
        dx[i]=dv*silu(read(z[i]));
        dz[i]=pack(dsilu(read(z[i]),dv*x[i]));
        dw[i]=read(dy[i])*v[i]*inv;
    }
}
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("Requires a C++ compiler")
    out = tmp_path_factory.mktemp("epilogues") / "ops.so"
    subprocess.run(
        [
            compiler,
            "-x",
            "c++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-I",
            str(Path(moe.__file__).parent),
            "-",
            "-o",
            str(out),
        ],
        input=_SOURCE,
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(str(out))

    def call(name, *args):
        op = getattr(lib, name)
        op.restype = None
        op(*(ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(a) for a in args))

    return call


def test_top_six(host):
    generator = torch.Generator().manual_seed(139)
    for batch in range(31):
        scores = torch.randn(3840, 128, generator=generator).sigmoid()
        bias = torch.randn(128, generator=generator) * 0.2
        ids = torch.empty(3840, 6, dtype=torch.long)
        selected = torch.empty(3840, 6)
        host("choose", scores, bias, ids, selected, len(ids))
        rank = scores + bias
        cutoff = rank.topk(6).values[:, -1:]
        index = torch.arange(128)
        expected = torch.where(rank > cutoff, index, torch.where(rank == cutoff, index + 128, 256)).argsort()[:, :6]
        assert torch.equal(ids, expected), batch
        assert torch.equal(selected, scores.gather(1, expected))
    scores.zero_()
    scores[1, [127, 37]] = 1
    host("choose", scores, bias.zero_(), ids, selected, 2)
    assert ids[:2].tolist() == [[0, 1, 2, 3, 4, 5], [37, 127, 0, 1, 2, 3]]


@pytest.mark.parametrize("k", [1, 6, 8])
def test_routes_and_backward(k):
    torch.manual_seed(36)
    x = torch.randn(73, 13).bfloat16().requires_grad_()
    ids = torch.randint(11, (len(x), k), dtype=torch.int32)
    plan = moe.route_tokens(x, ids=ids, experts=13)
    slots = ids.flatten().argsort(stable=True)
    assert torch.equal(slots, plan.slots.long())
    assert torch.equal(plan.offsets.diff(), torch.bincount(ids.flatten(), minlength=13))
    assert torch.equal(plan.tokens[plan.inverse], x[:, None].expand(-1, k, -1))
    weights = torch.randn(len(x), k, requires_grad=True)
    expert = torch.randn_like(plan.tokens, requires_grad=True)
    y = moe.weighted_unpermute(expert, weights, plan)
    ref = (expert.float()[plan.inverse] * weights.bfloat16().float().unsqueeze(-1)).sum(1).bfloat16()
    assert torch.equal(y, ref)
    for g, r in zip(
        torch.autograd.grad(y.sum(), (expert, weights)), torch.autograd.grad(ref.sum(), (expert, weights)), strict=True
    ):
        assert torch.equal(g, r)
    assert torch.equal(torch.autograd.grad(plan.tokens.sum(), x)[0], torch.full_like(x, k))
    assert runtime.load_module("moe", x.device) is None


def test_relu_square(host):
    x = torch.linspace(-6, 6, 4101).bfloat16().requires_grad_()
    dy = torch.randn_like(x)
    y, dx = torch.empty_like(x), torch.empty_like(x)
    host("pointwise", x, dy, y, dx, len(x))
    ref = x.relu().square()
    assert torch.equal(y, ref)
    assert torch.equal(dx, torch.autograd.grad(ref, x, dy)[0])


def test_convolution_boundaries_and_gradient(host):
    torch.manual_seed(471)
    n, width = 37, 17
    ids = torch.tensor([0] * 3 + [1] + [0] * 13 + [2] * 15 + [3] * 5, dtype=torch.int32)
    p = torch.randn(n, 10304).bfloat16()
    x = p[:, :width].float().requires_grad_()
    w = torch.randn(width, 4).bfloat16()
    b = torch.randn(width).bfloat16()
    wf, bf = w.float().requires_grad_(), b.float().requires_grad_()
    dy = torch.randn(n, 6144).bfloat16()
    y, dp = torch.empty_like(dy), torch.empty_like(p)
    partial = torch.empty((n + 15) // 16, 5, 6144)
    host("causal", p, w, b, ids, dy, y, dp, partial, n, width)
    doc = F.pad((ids[1:] != ids[:-1]).long(), (1, 0)).cumsum(0)
    v = bf
    for j in range(4):
        valid = (torch.arange(n) >= j) & (doc == doc.roll(j))
        v = v + x.roll(j, 0) * wf[:, 3 - j] * valid[:, None]
    ref = F.silu(v)
    dx, dw, db = torch.autograd.grad(ref, (x, wf, bf), dy[:, :width].float())
    assert torch.equal(y[:, :width], ref.bfloat16())
    assert torch.equal(dp[:, :width], dx.bfloat16())
    torch.testing.assert_close(partial.sum(0)[:, :width], torch.cat((dw.T, db[None])), atol=5e-6, rtol=3e-6)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_scan_planes(host, monkeypatch, dtype):
    generator = torch.Generator().manual_seed(472)
    projection = torch.randn(2, 17, 10304, generator=generator, dtype=torch.bfloat16, requires_grad=True)
    weight, bias = (projection.new_empty(shape, requires_grad=True) for shape in ((6144, 4), (6144,)))
    dt = torch.zeros(64, dtype=dtype, requires_grad=True)
    values = torch.randn(2, 17, 6144, generator=generator, dtype=torch.bfloat16)
    partials = torch.randn(4, 30784, generator=generator)

    class Scan:
        def launch(self, name, blocks, threads, args):
            if name == "conv":
                assert (blocks, threads) == (34 * 25, 256)
                x, key, query, delta = args[5:9]
                host("deinterleave", values, x, key, query, 34)
                delta.zero_()
            else:
                assert (name, blocks, threads) == ("conv_grad", 4 * 49, 128)
                dx, dk, dq, dg, ds, dp, sums = args[5:12]
                assert all(t.is_contiguous() for t in (dx, dk, dq))
                dp.copy_(torch.cat((dg, dx, dk, dq, ds), dim=-1))
                sums.copy_(partials)

    monkeypatch.setattr(mamba, "warmed", lambda *_: Scan())
    params = (projection, weight, bias, dt)
    outputs = ProjectionConv.apply(*params, None, (0.0, 10.0))
    for plane, expected in zip(outputs[1:4], values.split((4096, 1024, 1024), -1), strict=True):
        assert plane.is_contiguous() and torch.equal(plane, expected)
    grads = [torch.randn(*t.shape, generator=generator, dtype=t.dtype) for t in outputs]
    dp, dw, db, ddt = torch.autograd.grad(outputs, params, grads)
    assert torch.equal(dp, torch.cat(grads, dim=-1).bfloat16())
    w, b, t = partials.sum(0).split((24576, 6144, 64))
    assert torch.equal(dw, w.view(4, -1).T.bfloat16()) and torch.equal(db, b.bfloat16())
    assert torch.equal(ddt, t.bfloat16().to(dtype))


def test_gated_rms(host):
    torch.manual_seed(37)
    x, w = (torch.randn(512, requires_grad=True) for _ in range(2))
    z, dy = (torch.randn(512).bfloat16() for _ in range(2))
    y, dz = torch.empty_like(z), torch.empty_like(z)
    dx, dw = torch.empty_like(x), torch.empty_like(w)
    host("rms", x, z, w, dy, y, dx, dz, dw)
    z.requires_grad_()
    ref = F.rms_norm(x * F.silu(z.float()), (512,), w, eps=1e-5)
    gx, gz, gw = torch.autograd.grad(ref, (x, z, w), dy.float())
    assert torch.equal(y, ref.bfloat16())
    assert torch.equal(dz, gz)
    torch.testing.assert_close(dx, gx)
    torch.testing.assert_close(dw, gw)


@pytest.mark.parametrize("arch", ["90a", "100a", "103a", "120a"])
def test_moe_vector_instructions(arch):
    pytest.importorskip("cuda.bindings.nvrtc")
    ptx = runtime.compile_binary("moe", arch, ptx=True, use_cache=False).decode()
    for name in ("route", "relu2", "combine", "scatter_grad"):
        code = ptx.split(f".entry {name}(", 1)[1].split(".entry ", 1)[0]
        assert "ld.global.v4.u32" in code and "st.global.v4.u32" in code
        assert all(op not in code for op in ("div.s64", "div.u64", "rem.s64", "rem.u64"))


def test_argument_widths():
    x = torch.zeros(2)
    assert runtime._argument(x, x.device).value == x.data_ptr()
    assert runtime._argument(None, x.device).value is None
    with pytest.raises(OverflowError):
        runtime._argument(2**31, x.device)


class _HostModule:
    """Check launch arguments and custom adjoints independently of the warp implementation."""

    def capacity(self, name, threads):
        assert (name, threads) == ("route", 256)
        return 3

    def launch(self, name, blocks, threads, args, *, cooperative=False):
        assert threads == 256
        if name == "route":
            assert cooperative and 0 < blocks <= 3
            (
                scores,
                bias,
                ids,
                selected,
                x,
                sorted_x,
                hist,
                offsets,
                inverse,
                slots,
                rows,
                k,
                experts,
                width,
                pitch,
                live,
                tokens,
                groups,
            ) = args
            assert hist.shape == (blocks, threads) and x.stride() == (pitch, 1) and x.shape == (rows, width)
            assert ids.shape == (rows, k)
            if scores is not None:
                rank = scores + bias
                index = torch.arange(128)
                cutoff = rank.topk(6).values[:, -1:]
                ids.copy_(
                    torch.where(rank > cutoff, index, torch.where(rank == cutoff, index + 128, 256)).argsort()[:, :6]
                )
                selected.copy_(scores.gather(1, ids))
            flat = ids.flatten()
            valid = (flat >= 0) & (flat < experts)
            ordered = torch.where(valid, flat, experts).argsort(stable=True)[:live]
            slots.copy_(ordered)
            sorted_x.copy_(x[ordered // k])
            inverse.fill_(live).flatten()[ordered] = torch.arange(live, dtype=inverse.dtype)
            ends = torch.bincount(flat[valid], minlength=experts).cumsum(0)
            if tokens is None:
                offsets[0] = 0
                offsets[1:].copy_(ends)
            else:
                offsets[:-1].copy_(ends)
                offsets[-1] = ends[-1] == live
                inverse.copy_(inverse.sort(1).values)
                tokens.copy_(ordered // k)
                groups.copy_(flat[ordered])
        elif name == "combine":
            src, gates, inv, out, n, rows, k, width, wide = args
            assert blocks == rows
            assert inv.shape == (rows, k) and src.shape == (n, width) and wide == int(inv.dtype == torch.long)
            vals = src.float() if gates is None else src.float() * gates.float().unsqueeze(1)
            out.copy_(torch.cat((vals, vals.new_zeros((1, width))))[inv].sum(1))
        else:
            assert name == "scatter_grad"
            grad, y, gates, rows, slots, de, dw, live, count, pitch, width, n = args
            assert blocks == (n + 7) // 8 and n == len(rows)
            assert grad.shape == (count, width) and grad.stride(0) == pitch and len(y) == len(rows) <= live
            de.copy_(grad[rows] * gates[:, None])
            dw[slots] = (grad[rows].float() * y.float()).sum(1).bfloat16().float()


def test_route_launch_and_gradients(monkeypatch):
    torch.manual_seed(81)
    x = torch.randn(311, 21, dtype=torch.bfloat16, requires_grad=True)
    logits = torch.randn(len(x), 128, requires_grad=True)
    bias = torch.randn(128)
    ref = moe.route_tokens(x, logits=logits, bias=bias)
    ref_y = moe.weighted_unpermute(ref.tokens, ref.scores, ref)
    monkeypatch.setattr(moe, "load_module", lambda *_: _HostModule())
    plan = moe.route_tokens(x, logits=logits, bias=bias)
    for field, expected in zip(plan, ref, strict=True):
        assert torch.equal(field, expected)
    y = moe.weighted_unpermute(plan.tokens, plan.scores, plan)
    assert torch.equal(y, ref_y)
    dy = torch.randn_like(y)
    got = torch.autograd.grad(y, (x, logits), dy)
    expected = torch.autograd.grad(ref_y, (x, logits), dy)
    for g, r in zip(got, expected, strict=True):
        assert torch.equal(g, r)


def test_runtime_without_toolkit(monkeypatch, caplog):
    """Missing NVRTC must leave the native implementation available."""

    def unavailable(*_args):
        raise ImportError("offline compiler unavailable")

    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "device", lambda _: nullcontext())
        m.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
        m.setattr(runtime, "compile_binary", unavailable)
        assert runtime._load.__wrapped__("moe", torch.device("cuda", 0)) is None
    assert "offline compiler unavailable" in caplog.text


@pytest.mark.parametrize("sm", [90, 100, 103, 120])
def test_admission_is_cached_and_rank_uniform(monkeypatch, sm):
    monkeypatch.delenv("HALO_CUDA_NVRTC", raising=False)
    calls = []
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: divmod(sm, 10))
    monkeypatch.setattr(admission, "_warmed_modules", {})
    monkeypatch.setattr(admission, "load_module", lambda *args: _HostModule())
    monkeypatch.setattr(_HostModule, "function", lambda _, name: calls.append(name), raising=False)
    monkeypatch.setattr(admission, "check_moe", lambda _: True)
    monkeypatch.setattr(admission, "check_mamba", lambda _: False)
    monkeypatch.setattr(admission, "check_optimizer", lambda _: False)
    admission._checked.cache_clear()
    try:
        monkeypatch.delenv("HALO_NEMOTRON_NVRTC", raising=False)
        admission.warm_nemotron(device, list)
        assert list(admission._warmed_modules) == [("moe", device)]
        monkeypatch.setenv("HALO_NEMOTRON_NVRTC", "1")
        monkeypatch.setenv("HALO_CUDA_NVRTC", "0")
        admission.warm_nemotron(device, list)
        assert not admission._warmed_modules
        for mode in ("auto", "1"):
            monkeypatch.setenv("HALO_CUDA_NVRTC", mode)
            admission.warm_nemotron(device, list)
            assert list(admission._warmed_modules) == [("moe", device)]
        monkeypatch.delenv("HALO_CUDA_NVRTC")
        admission.warm_nemotron(device, lambda votes: [0, 0, 0])
        assert not admission._warmed_modules and len(calls) == 10
        monkeypatch.setenv("HALO_NEMOTRON_NVRTC", "0")
        admission.warm_nemotron(device, list)
        assert not admission._warmed_modules
        monkeypatch.setenv("HALO_NEMOTRON_NVRTC", "invalid")
        with pytest.raises(ValueError):
            admission.warm_nemotron(device, list)
        admission._checked.cache_clear()
        monkeypatch.setenv("HALO_NEMOTRON_NVRTC", "auto")
        monkeypatch.setattr(admission, "load_module", lambda *_: None)
        admission.warm_nemotron(device, list)
        assert not admission._warmed_modules
    finally:
        admission._checked.cache_clear()


@pytest.mark.parametrize("corrupt", [None, "vector", "tail"])
def test_probe_rejects_wrong_adjoint(host, corrupt):
    class Probe(_HostModule):
        device = torch.device("cpu")

        def launch(self, name, blocks, threads, args, *, cooperative=False):
            if name == "select_top6":
                host("choose", *args)
            elif name == "relu2":
                x, dy, y, dx, *_ = args
                assert blocks == len(x)
                y.copy_(x.relu().square())
                dx.copy_(2 * x.relu() * dy)
                if (corrupt == "vector" and x.size(1) > threads * 8) or (corrupt == "tail" and x.size(1) % 8):
                    dx[0, -1] += 1
            else:
                super().launch(name, blocks, threads, args, cooperative=cooperative)

    assert admission.check_moe(Probe()) == (not corrupt)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
