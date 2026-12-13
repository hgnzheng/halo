"""Run the same vector loads, stores and arithmetic on CPU. One host thread per CUDA lane."""

import ctypes
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.families.gpt_oss_experts import _route_grads
from halo.env import cuda_nvrtc_enabled
from halo.kernels import moe_permute
from halo.kernels.cuda_nvrtc import experts, runtime, startup
from halo.models.families.gpt_oss_sft import norm_forward
from halo.optimizers import adamw_bf16

_HOST = r"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <pthread.h>
#include <thread>
#include <vector>
using std::min;
using std::max;
#define __global__
#define __shared__ static
#define HOST_LANES
struct float4 { float x,y,z,w; };
float4 make_float4(float x,float y,float z,float w) { return {x,y,z,w}; }
float rsqrtf(float x) {return 1.f / sqrtf(x);}
struct Index { int x; };
thread_local Index threadIdx;
Index blockIdx,gridDim;
pthread_barrier_t barrier;
void __syncthreads() {pthread_barrier_wait(&barrier);}
namespace cooperative_groups {
struct grid {void sync(){__syncthreads();}};
grid this_grid(){return {};}
}
void atomicAdd(int* addr,int n) { __atomic_fetch_add(addr,n,__ATOMIC_RELAXED); }
int __popc(unsigned n) {return __builtin_popcount(n);}
unsigned __match_any_sync(unsigned, int id) {
    static int ids[256];
    int t=threadIdx.x;
    ids[t]=id;
    __syncthreads();
    unsigned mask=0;
    for(int j=0;j<32;++j) if(ids[(t&~31)+j]==id) mask|=1u<<j;
    __syncthreads();
    return mask;
}
float __shfl_xor_sync(unsigned, float x, int delta) {
    static float tmp[256];
    int t=threadIdx.x;
    tmp[t]=x;
    __syncthreads();
    float other=tmp[t^delta];
    __syncthreads();
    return other;
}
int __shfl_up_sync(unsigned, int x, int delta) {
    static int tmp[256];
    int t=threadIdx.x;
    tmp[t]=x;
    __syncthreads();
    int other=(t%32>=delta) ? tmp[t-delta] : x;
    __syncthreads();
    return other;
}
int __reduce_add_sync(unsigned, int x) {
    static int tmp[256];
    int t=threadIdx.x;
    tmp[t]=x;
    __syncthreads();
    int sum=0;
    for(int j=0;j<32;++j) sum+=tmp[(t&~31)+j];
    __syncthreads();
    return sum;
}
#include "experts.cu"
extern "C" void run(void (*invoke)(void**), void** args, int blocks, int threads) {
    pthread_barrier_init(&barrier,nullptr,threads);
    gridDim.x=blocks;
    for(int b=0;b<blocks;++b) {
        blockIdx.x=b;
        std::vector<std::thread> pool;
        for(int t=0;t<threads;++t)
            pool.emplace_back([=](){threadIdx.x=t;invoke(args);});
        for(auto& thread:pool) thread.join();
    }
    pthread_barrier_destroy(&barrier);
}
template<typename... Ts,size_t... I>
void invoke(void (*fn)(Ts...),void** args,std::index_sequence<I...>){
    fn((*static_cast<Ts*>(args[I]))...);
}
template<typename... Ts>
void call(void (*fn)(Ts...),void** args){invoke(fn,args,std::index_sequence_for<Ts...>{});}
#define ENTRY(name) extern "C" void host_##name(void** a){call(name,a);}
ENTRY(route)
ENTRY(combine)
ENTRY(scatter_grad)
ENTRY(glu)
ENTRY(rmsnorm_fwd)
ENTRY(rmsnorm_bwd)
ENTRY(rmsnorm_dw)
"""


class Host:
    def __init__(self, lib):
        self.lib = lib

    def launch(self, name, blocks, threads, args, *, cooperative=False):
        assert threads == (128 if name == "scatter_grad" else 256)
        assert not cooperative or blocks == 1
        values = [
            ctypes.c_void_p(t.data_ptr() if t is not None else 0)
            if isinstance(t, torch.Tensor) or t is None
            else ctypes.c_float(t)
            if isinstance(t, float)
            else ctypes.c_int(t)
            for t in args
        ]
        table = (ctypes.c_void_p * len(args))(*(ctypes.addressof(v) for v in values))
        self.lib.run(getattr(self.lib, "host_" + name), table, blocks, threads)

    def capacity(self, name, threads):
        return 1


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")
    out = tmp_path_factory.mktemp("host") / "experts.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fno-strict-aliasing",
            "-ffp-contract=off",
            "-pthread",
            "-fPIC",
            "-shared",
            "-I",
            str(Path(experts.__file__).parent),
            "-x",
            "c++",
            "-",
            "-o",
            str(out),
        ],
        input=_HOST,
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(str(out))
    lib.run.restype = None
    return Host(lib)


def test_auto_compilation_default(monkeypatch, caplog):
    monkeypatch.delenv("HALO_CUDA_NVRTC", raising=False)
    assert cuda_nvrtc_enabled()
    monkeypatch.setenv("HALO_CUDA_NVRTC", "Auto")
    assert cuda_nvrtc_enabled()
    assert "Ignoring invalid HALO_CUDA_NVRTC" not in caplog.text
    monkeypatch.setenv("HALO_CUDA_NVRTC", "0")
    assert not cuda_nvrtc_enabled()


def test_numerical_startup_check_and_fallback(monkeypatch, host):
    device = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(runtime, "_warmed_modules", {})
    monkeypatch.setattr(runtime, "load_module", lambda name, _: host)
    entries = set()
    monkeypatch.setattr(host, "function", entries.add, raising=False)

    # Simulate an incorrect optimizer result and a valid expert module.
    def mismatch(*args):
        raise AssertionError("incorrect optimizer output")

    monkeypatch.setattr(startup, "_verify_adam", mismatch)
    startup._warm.__wrapped__(device)
    assert entries == {
        "route", "combine", "scatter_grad", "glu", "rmsnorm_fwd", "rmsnorm_bwd", "rmsnorm_dw",
        "clip_adamw", "scaled_adamw",
    }
    x = torch.empty(1)
    assert runtime.warmed("experts", x) is host
    assert runtime.warmed("adamw", x) is None
    assert runtime._candidate.get() is None


def test_route_prefix_across_warps(monkeypatch, host):
    monkeypatch.setattr(experts, "warmed", lambda *_: host)
    ids = torch.arange(512).reshape(64, 8).remainder(256)
    ids[0, 0], ids[-1, -2] = -1, 31
    counts = torch.bincount(ids[ids >= 0], minlength=256)
    x = torch.arange(256).reshape(64, 4).bfloat16()
    weights = torch.ones_like(ids, dtype=torch.float32)
    plan = experts.permute(x, ids, weights, 256, counts.tolist(), packed=True)
    assert torch.equal(plan[4], counts.cumsum(0))
    assert torch.equal(plan[1], ids.flatten().argsort(stable=True)[1:])
    counts[0] += 1
    with pytest.raises(RuntimeError, match="receive counts disagree"):
        experts.permute(x, ids, weights, 256, counts.tolist(), packed=True)


@pytest.mark.parametrize("packed,fp", [(True, False), (False, True), (False, False)])
def test_permute_and_reverse(packed, fp, monkeypatch, host):
    monkeypatch.setattr(experts, "warmed", lambda *_: host)
    torch.manual_seed(21)
    k = 8 if packed else 4
    ids = torch.randint(-2, 5, (71, k))
    x = torch.randn(71, 16).bfloat16()[:, :12]
    weights = torch.randn(ids.shape)
    counts = tuple(int((ids == i).sum()) for i in range(6))
    plan = experts.permute(x, ids, weights, 6, counts, packed=packed, fp=fp)
    sorted_x, idx, gates, groups, ends, inv, dest = plan
    live = sum(counts)
    flat = ids.flatten()
    slots = flat.masked_fill(flat < 0, 6).argsort(stable=True)[:live]
    expected = torch.full_like(flat, live)
    expected[slots] = torch.arange(live)
    assert torch.equal(ends, torch.tensor(counts).cumsum(0))
    assert torch.equal(inv, expected.view_as(ids).sort(1).values)
    if not packed:
        assert torch.equal(dest, expected)
    assert torch.equal(idx, slots if packed else slots // k)
    assert torch.equal(groups, flat[slots])
    assert torch.equal(sorted_x, x[slots // k])
    assert torch.equal(gates, weights.flatten()[slots].to(gates.dtype))
    bias = torch.randn(6, 12).bfloat16() if not packed else None
    z = sorted_x if packed else sorted_x + bias[groups]
    ref = torch.cat([z.float() * gates.float()[:, None], torch.zeros(1, 12)])[inv].sum(1)
    y = experts.combine(sorted_x, inv, gates, bias, groups)
    torch.testing.assert_close(y, ref.bfloat16(), rtol=0.008, atol=1.0e-5)
    grad = torch.randn_like(x)
    de, dw = experts.scatter(grad, sorted_x, gates, idx, packed_k=k if packed else 0, bias=bias, groups=groups)
    g = grad[slots // k].float()
    assert torch.equal(de, (g * gates.float()[:, None]).bfloat16())
    ref_dw = (g * z.float()).sum(1).to(gates.dtype)
    if packed:
        assert not dw[ids < 0].any()
        dw = dw.flatten()[slots]
    torch.testing.assert_close(dw.float(), ref_dw.float())


@pytest.mark.parametrize("native", [True, False])
def test_route_grads_with_bias_and_empty_expert(native, host, monkeypatch):
    monkeypatch.setattr(experts, "warmed", lambda *_: host if native else None)
    torch.manual_seed(1234)
    slots = torch.tensor([0, 3, 9, 1, 8])
    groups = torch.tensor([0, 0, 0, 2, 2])
    recv = torch.randn(3, 32).bfloat16()
    y = torch.randn(5, 32).bfloat16()
    gates = torch.randn(5).bfloat16()
    bias = torch.randn(4, 32).bfloat16()
    if native:
        mask = y.new_empty((len(bias), len(y)))
        dy, dw = experts.scatter(recv, y, gates, slots, packed_k=4, bias=bias, groups=groups, mask=mask)
        assert torch.equal(mask, (torch.arange(4)[:, None] == groups).bfloat16())
    else:
        dy, dw = _route_grads(recv, y, gates, slots, bias, groups, (3, 4))
    gathered = recv[slots // 4]
    assert torch.equal(dy, gathered * gates[:, None])
    expected = torch.zeros(12)
    expected[slots] = (gathered.float() * (y + bias[groups]).float()).sum(1).bfloat16().float()
    assert torch.equal(dw, expected.view(3, 4))


@pytest.mark.parametrize("offset", [0, 4])
def test_scatter_preserves_four_channel_sums_and_tail(monkeypatch, host, offset):
    monkeypatch.setattr(experts, "warmed", lambda *_: host)
    y = torch.zeros(2, 1032, dtype=torch.bfloat16)[:, offset : offset + 1028]
    # Summing eight consecutive channels first would lose the one at column four.
    y[:, 0], y[:, 4], y[:, 1024] = 2**30, 1, -(2**30)
    grad = torch.ones_like(y)
    grad[:, -1] = 3
    de, dw = experts.scatter(grad, y, torch.ones(2), torch.tensor([1, 2]), packed_k=2)
    assert torch.equal(de, grad)
    assert torch.equal(dw, torch.tensor([[0.0, 1.0], [1.0, 0.0]]))


@pytest.mark.parametrize(
    "clamp,interleaved,bias_layout,width",
    [
        (None, False, None, 16),
        ((1.702, 2.0), False, "split", 16),
        ((1.702, 2.0), True, None, 16),
        ((1.702, 2.0), True, "split", 16),
        ((1.702, 2.0), True, "packed", 16),
        ((1.702, 2.0), True, "packed", 12),
    ],
)
def test_glu_reconstruction(host, monkeypatch, clamp, interleaved, bias_layout, width):
    monkeypatch.setattr(experts, "warmed", lambda *_: host)
    torch.manual_seed(113)
    x = torch.randn(7, 2 * width).bfloat16()
    x[0, :] = torch.tensor([-2.0, 2.0, -3.0, 3.0] * (width // 2))
    g, u = x.chunk(2, 1) if not interleaved else x.view(7, width, 2).unbind(-1)
    y, dy = torch.empty(7, width, dtype=x.dtype), torch.randn(7, width).bfloat16()
    bg, bu = torch.randn(2, 3, width).bfloat16()
    groups = torch.arange(7) % 3
    bg[0].zero_()
    bu[0].zero_()
    if bias_layout == "packed":
        bgu = torch.stack((bg, bu), dim=-1).reshape(3, 2 * width).contiguous()
        biases = (bgu, None, groups)
    elif bias_layout == "split":
        biases = (bg, bu, groups)
    else:
        biases = (None,) * 3
    a, b = (g + bg[groups], u + bu[groups]) if bias_layout else (g, u)
    a, b = a.float().requires_grad_(), b.float().requires_grad_()
    if clamp:
        c = a.clamp(max=2.0)
        ref = c * (1.702 * c).sigmoid() * (b.clamp(-2.0, 2.0) + 1)
    else:
        ref = torch.nn.functional.gelu(a, approximate="tanh") * b
    ref.backward(dy.float())
    dg, du = (torch.empty_like(x), None) if interleaved else (g, u)
    args = (x, None) if interleaved else (g, u)
    assert experts.glu(*args, y, dy, dg, du, biases=biases, clamp=clamp)
    if interleaved:
        dg, du = dg.view(7, width, 2).unbind(-1)
    for actual, want in ((y, ref), (dg, a.grad), (du, b.grad)):
        torch.testing.assert_close(actual, want.bfloat16(), rtol=0.008, atol=2.0e-6)


@pytest.mark.parametrize("dtype,expected", [(None, "cuda"), (torch.bfloat16, "triton"), (torch.float32, "triton")])
def test_combine_preserves_router_multiply_add(monkeypatch, dtype, expected):
    monkeypatch.setattr(moe_permute, "combine", lambda *args: "cuda")
    monkeypatch.setattr(moe_permute, "_gather_reduce", lambda *args, **kwargs: "triton")
    weight = None if dtype is None else torch.ones(1, dtype=dtype)
    assert moe_permute.gather_reduce_rows(SimpleNamespace(is_cuda=True), None, weight) == expected


@pytest.mark.parametrize("quack", [False, True])
def test_admitting_experts_keeps_the_original_rmsnorm(quack, monkeypatch):
    calls = []

    class Norm:
        def forward(self, hidden):
            calls.append(("stock", hidden))
            return "stock"

    def quack_norm(hidden, weight, *, eps):
        calls.append(("quack", hidden, weight, eps))
        return "quack"

    hidden = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
    norm = Norm()
    norm.weight, norm.variance_epsilon = object(), 1e-5
    norm._halo_quack_rmsnorm = quack_norm if quack else None
    monkeypatch.setattr(experts, "warmed", lambda *_: object())
    assert norm_forward(norm, hidden) == ("quack" if quack else "stock")
    assert calls == ([("quack", hidden, norm.weight, 1e-5)] if quack else [("stock", hidden)])


@pytest.mark.parametrize("wdtype", [torch.bfloat16, torch.float32])
def test_host_rmsnorm_fwd_and_bwd(host, monkeypatch, wdtype):
    monkeypatch.setattr(experts, "warmed", lambda *_: host)
    torch.manual_seed(321)
    x = torch.randn(2, 5, 2880, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(2880, dtype=wdtype, requires_grad=True)
    dy = torch.randn_like(x)
    y = experts.rmsnorm(x, w, 1e-5)
    assert y is not None
    z = x.float()
    ref = (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5) * w.float()).bfloat16()
    torch.testing.assert_close(y, ref, rtol=1e-2, atol=1e-2)
    gx, gw = torch.autograd.grad(y, (x, w), dy)
    rx, rw = torch.autograd.grad(ref, (x, w), dy)
    torch.testing.assert_close(gx, rx, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gw, rw, rtol=2e-2, atol=2e-2)


def test_optimizer_table_and_rollback(monkeypatch):
    params = [torch.nn.Parameter(torch.ones(5, dtype=dt)) for dt in (torch.bfloat16, torch.float32, torch.float32)]
    groups = [
        {"params": params[:1], "param_names": ["one"], "weight_decay": 0.01},
        {"params": params[1:], "param_names": ["two", "absent"], "weight_decay": 0.0},
    ]
    opt = adamw_bf16.AdamWBF16(groups, lr=0.002, use_triton=True)
    for p in params[:2]:
        p.grad = torch.ones_like(p)
    calls = []

    def apply(module, updates, hparams, scale, skip, divisor):
        calls.append((updates, scale, skip, divisor))
        return True

    monkeypatch.setattr(adamw_bf16, "warmed", lambda *_: object())
    monkeypatch.setattr(adamw_bf16, "step_with_scale_", apply)
    opt.defer_grad_scale(torch.tensor(0.125))
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    assert len(calls) == 1
    updates, scale, skip, divisor = calls[0]
    assert skip and divisor == 1 and scale == 0.125
    assert len(updates) == 2 and updates[0].decay and not updates[1].decay
    assert all(opt.state[p]["step"] == 1 for p in params)
    opt.settle_step(True)
    assert not opt.state
    opt.step()
    assert len(calls) == 2 and updates[0].seed == calls[-1][0][0].seed
    assert calls[-1][1] is None


def test_unsupported_views_keep_native_path(monkeypatch):
    monkeypatch.setattr(experts, "warmed", lambda *_: object())
    x = torch.ones(3, 16, dtype=torch.bfloat16)
    assert not experts.glu(x[:, 1:9], x[:, 8:], x[:, :8])
    assert experts.combine(x.T, torch.zeros(3, 1, dtype=torch.long)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
