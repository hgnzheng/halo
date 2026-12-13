"""Run the same vector loads, stores and arithmetic on CPU. One host thread per CUDA lane."""

import ctypes
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.families import gemma4 as gemma4_family
from halo.distributed.expert_parallel.moe_layer import backward_overlap as block
from halo.env import cuda_nvrtc_enabled
from halo.kernels import fused_glu, gemma4_residual, moe_permute
from halo.kernels.cuda_nvrtc import experts, runtime, startup
from halo.optimizers import adamw_bf16
from halo.runtime.consensus import rank_min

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
ENTRY(residual)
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
    monkeypatch.setattr(host, "function", lambda name: None, raising=False)

    # Simulate an incorrect optimizer result and a valid expert module.
    def mismatch(*args):
        raise AssertionError("incorrect optimizer output")

    monkeypatch.setattr(startup, "_verify_adam", mismatch)
    startup._warm.__wrapped__(device)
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


@pytest.mark.parametrize("width", [4, 12, 1020, 1024, 1028, 2052, 2816, 2820])
def test_packed_scatter_reuses_only_the_expert_output(monkeypatch, host, width):
    monkeypatch.setattr(experts, "warmed", lambda *_: host)
    torch.manual_seed(113)
    # Pairs of distinct router slots read the same token. Negative slots read neither input.
    slots = torch.tensor([7, -1, 16, 0, 9, -2, 23])
    gates = torch.tensor([-0.0, 0, 0.25, 0.625, -0.375, 0, 0.125], dtype=torch.bfloat16)
    grad = torch.randn(3, width + 4).bfloat16()[:, 4:]
    y = torch.randn(len(slots), width).bfloat16()
    y[slots < 0] = float("nan")
    original = y.clone()
    expected_de, expected_dr = moe_permute.packed_route_grads(grad, y, gates, slots)
    assert expected_de.data_ptr() != y.data_ptr()
    assert torch.equal(y.view(torch.int16), original.view(torch.int16))
    de, dr = moe_permute.packed_route_grads(grad, y, gates, slots, reuse_output=True)
    assert de is y
    assert torch.equal(de.view(torch.int16), expected_de.view(torch.int16))
    assert torch.equal(dr.view(torch.int32), expected_dr.view(torch.int32))
    assert not de[slots < 0].count_nonzero()
    assert dr.count_nonzero() == (slots >= 0).sum()


@pytest.mark.parametrize("tokens", [0, 3])
def test_empty_packed_scatter_skips_both_kernels(monkeypatch, tokens):
    monkeypatch.setattr(experts, "warmed", lambda *_: object())
    grad = torch.empty(tokens, 12, dtype=torch.bfloat16)
    y = grad.new_empty((0, 12))
    for reuse in (False, True):
        de, dr = moe_permute.packed_route_grads(
            grad, y, y.new_empty(0), torch.empty(0, dtype=torch.long), reuse_output=reuse
        )
        assert de is not y and de.shape == y.shape and de.dtype == y.dtype
        assert torch.equal(dr, torch.zeros(tokens, 8)) and dr.dtype == torch.float32


@pytest.mark.parametrize(
    "case", ["grad", "gates", "idx", "view", "offset", "pitch", "requires_grad", "unpacked", "bias", "fp32"]
)
def test_scatter_rejects_unsafe_reuse(monkeypatch, host, case):
    monkeypatch.setattr(experts, "warmed", lambda *_: host)
    y = torch.ones(3, 16, dtype=torch.bfloat16)
    grad = y.new_full((2, 16), 3)
    gates = y.new_full((3,), 0.5)
    idx = torch.tensor([0, 1, 0] if case == "unpacked" else [0, 1, 8])
    bias = groups = None
    # Offset and retyped inputs defeat a comparison of the tensors' first element pointers.
    if case == "grad":
        grad = y[1:]
    elif case == "gates":
        gates = y[1, :3]
    elif case == "idx":
        idx = y.view(torch.long)[1, :3].copy_(idx)
    elif case == "view":
        y = y.view_as(y)
    elif case == "offset":
        y = y.new_ones((4, 16))[1:].detach()
    elif case == "pitch":
        y = y.new_ones((3, 20))[:, :16].detach()
    elif case == "requires_grad":
        y.requires_grad_()
    elif case == "bias":
        bias, groups = y.new_ones((1, 16)), torch.zeros(3, dtype=torch.long)
    elif case == "fp32":
        gates = gates.float()
    original = y.clone()
    de, _ = experts.scatter(
        grad, y, gates, idx, packed_k=0 if case == "unpacked" else 8, bias=bias, groups=groups, reuse_output=True
    )
    assert de.data_ptr() != y.data_ptr() and torch.equal(y, original)


@pytest.mark.parametrize("budget,leased", [(1 << 20, False), (192, False), (1, False), (192, True)])
def test_expert_block_reuses_only_private_recomputation(monkeypatch, host, budget, leased):
    monkeypatch.setattr(experts, "warmed", lambda *_: host)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    aliases = []
    launch = host.launch

    def observe(name, blocks, threads, args, **kwargs):
        if name == "scatter_grad":
            aliases.append(args[1] is args[6])
        launch(name, blocks, threads, args, **kwargs)

    monkeypatch.setattr(host, "launch", observe)
    done = SimpleNamespace(current_stream_wait=lambda: None)
    backend = SimpleNamespace(
        combine_backward=lambda grad, handle: grad,
        dispatch_backward_async=lambda dx, dr, handle: (dx, dr, done),
    )
    owner = SimpleNamespace(
        dispatcher=SimpleNamespace(
            hopper_ep=False,
            backend=backend,
            dispatch=lambda x, ids, w, owner: (x, ids, w, None, (3,)),
            combine=lambda out, *args, **kwargs: out,
        ),
        experts_per_rank=1,
        _require_recv_counts=lambda counts: counts,
        _fused_glu_mul=fused_glu.GluCombine.gelu_tanh(),
        _gemma_activation_budget=(budget, 1 << 30),
    )
    torch.manual_seed(31)
    ids = torch.full((2, 8), -1, dtype=torch.long)
    ids[0, :2] = ids[1, 3] = 0
    x = torch.randn(2, 16, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.rand(2, 8, requires_grad=True)
    up = torch.randn(1, 16, 16, dtype=x.dtype, requires_grad=True)
    down = torch.randn(1, 8, 16, dtype=x.dtype, requires_grad=True)
    result = block.GemmaExpertBlock.apply(x, ids, weights, up, down, owner)
    # Three packed inputs and gate/up pairs cost 192 bytes. Saving y costs another 96.
    saved = result.grad_fn.saved_tensors[5]
    assert (saved is None) == (budget < 288)
    if leased:
        result.grad_fn._expert_output_lease = object()
    grad = torch.randn_like(result)
    inputs = (x, weights, up, down)
    reference = torch.autograd.grad(result, inputs, grad, retain_graph=True)
    for retain in (True, False):
        actual = torch.autograd.grad(result, inputs, grad, retain_graph=retain)
        for got, want in zip(actual, reference, strict=True):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    assert aliases == [False, False, saved is None and not leased]


@pytest.mark.parametrize("clamp,interleaved", [(None, False), ((1.702, 2.0), False), ((1.702, 2.0), True)])
def test_glu_reconstruction(host, monkeypatch, clamp, interleaved):
    monkeypatch.setattr(experts, "warmed", lambda *_: host)
    torch.manual_seed(113)
    x = torch.randn(7, 32).bfloat16()
    x[0, :] = torch.tensor([-2.0, 2.0, -3.0, 3.0] * 8)
    g, u = x.chunk(2, 1) if not interleaved else x.view(7, 16, 2).unbind(-1)
    y, dy = torch.empty(7, 16, dtype=x.dtype), torch.randn(7, 16).bfloat16()
    bg, bu = torch.randn(2, 3, 16).bfloat16()
    groups = torch.arange(7) % 3
    bg[0].zero_()
    bu[0].zero_()
    biases = (bg, bu, groups) if clamp and not interleaved else (None,) * 3
    a, b = (g + bg[groups], u + bu[groups]) if biases[0] is not None else (g, u)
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
        dg, du = dg.view(7, 16, 2).unbind(-1)
    for actual, want in ((y, ref), (dg, a.grad), (du, b.grad)):
        torch.testing.assert_close(actual, want.bfloat16(), rtol=0.008, atol=2.0e-6)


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


@pytest.mark.parametrize("pair", [False, True])
def test_residual_and_norm_gradients(monkeypatch, host, pair):
    monkeypatch.setattr(gemma4_residual, "warmed", lambda *_: host)
    torch.manual_seed(56)
    a, b, r = [torch.randn(2, 2816, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    w, wa, wb = [torch.randn(2816, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    scalar = torch.tensor(0.7)
    eps = 1.0e-5

    def norm(t, weight):
        z = t.float()
        return (z * torch.rsqrt(z.square().mean(1, keepdim=True) + eps) * weight.float()).bfloat16()

    v = norm(a, wa) + norm(b, wb) if pair else a
    ref = (r + norm(v, w)) * scalar
    y = gemma4_residual.GemmaResidual.apply(
        a, b if pair else None, r, wa if pair else None, wb if pair else None, w, scalar, eps
    )
    params = [a, w, r] + ([b, wa, wb] if pair else [])
    dy = torch.randn_like(y)
    actual = torch.autograd.grad(y, params, dy)
    expected = torch.autograd.grad(ref, params, dy)
    for out, target in zip((y, *actual), (ref, *expected), strict=True):
        torch.testing.assert_close(out, target, rtol=0.016, atol=0.002)


def test_startup_cross_rank_min_vote_declines_divergent_unit(monkeypatch, host):
    device = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(runtime, "_warmed_modules", {})
    monkeypatch.setattr(runtime, "load_module", lambda name, _: host)
    monkeypatch.setattr(host, "function", lambda name: None, raising=False)
    monkeypatch.setattr(startup, "_verify_adam", lambda *_: None)

    votes = []

    def peer_declines_adamw(local):
        votes.append(list(local))
        return [local[0], 0]

    startup._warm.__wrapped__(device, agree=peer_declines_adamw)
    x = torch.empty(1)
    assert votes == [[1, 1]]
    assert runtime.warmed("experts", x) is host
    assert runtime.warmed("adamw", x) is None
    assert runtime._candidate.get() is None

    # Non-BF16 rank must still join the collective vote so multi-rank startup cannot hang.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 0))
    startup._warm.__wrapped__(device, agree=peer_declines_adamw)
    assert votes == [[1, 1], [0, 0]]
    assert runtime.warmed("experts", x) is None
    assert runtime.warmed("adamw", x) is None

    # EPGemma4MoELayer passes rank_min into warm_experts.
    seen = []

    def fake_warm(dev, *, agree=None):
        seen.append((dev, agree))

    monkeypatch.setattr(gemma4_family, "warm_experts", fake_warm)
    monkeypatch.setattr(gemma4_family.EPMoELayerBase, "_warm_expert_gemm", lambda *a, **kw: None)
    layer = gemma4_family.EPGemma4MoELayer.__new__(gemma4_family.EPGemma4MoELayer)
    layer.training = False
    layer.dispatcher = SimpleNamespace(hopper_ep=False)
    layer.ep_size = 1
    layer.experts_per_rank = 16
    layer._warm_expert_gemm(torch.device("cpu"), torch.bfloat16, 2816)
    assert seen == [(torch.device("cpu"), rank_min)]


def test_cooperative_capacity_respects_deepep_reserved_sms(monkeypatch):
    occupancy_calls = []
    launched = []

    class _FakeDriver:
        class CUdevice_attribute:
            CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 1

        @staticmethod
        def cuModuleLoadData(binary):
            return (0, "mod")

        @staticmethod
        def cuModuleGetFunction(mod, name):
            return (0, name)

        @staticmethod
        def cuCtxGetDevice():
            return (0, 0)

        @staticmethod
        def cuDeviceGetAttribute(attr, dev):
            return (0, 1)

        @staticmethod
        def cuOccupancyMaxActiveBlocksPerMultiprocessor(fn, threads, smem):
            occupancy_calls.append((fn, threads))
            return (0, 4)

        @staticmethod
        def CUstream(s):
            return s

        @staticmethod
        def cuLaunchCooperativeKernel(fn, gx, gy, gz, bx, by, bz, smem, stream, params):
            launched.append((fn, gx, bx))
            return (0,)

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=132))

    module = runtime.Module.__new__(runtime.Module)
    module.driver = _FakeDriver
    module.device = torch.device("cpu")
    module.module = "mod"
    module._functions = {}
    module._capacities = {}
    module._sm_count = None

    reserved = [0]
    monkeypatch.setattr(runtime, "_reserved_sms_provider", lambda device_index: reserved[0])

    assert module.capacity("route", 256) == 4 * 132
    reserved[0] = 24
    assert module.capacity("route", 256) == 4 * (132 - 24)
    reserved[0] = 80
    assert module.capacity("route", 256) == 4 * (132 - 80)
    # No safe cooperative grid remains when communication reserves every SM.
    reserved[0] = 132
    assert module.capacity("route", 256) == 0
    reserved[0] = 200
    assert module.capacity("route", 256) == 0
    # per_sm occupancy is queried once and cached while SM reservation stays live.
    assert occupancy_calls == [(b"route", 256)]

    reserved[0] = 80
    with pytest.raises(ValueError, match="Grid exceeds cooperative launch capacity"):
        module.launch("route", 4 * 52 + 1, 256, (), cooperative=True)
    module.launch("route", 4 * 52, 256, (), cooperative=True)
    assert launched == [(b"route", 208, 256)]


def test_deepep_backends_drive_cooperative_sm_reservation(monkeypatch):
    class _FakeElastic:
        def __init__(self, group, *, num_max_tokens_per_rank, **kwargs):
            self.capacity = num_max_tokens_per_rank

        def get_theoretical_num_sms(self, num_experts, num_topk):
            return 24

        def destroy(self):
            pass

    class _FakeLegacy:
        num_sms = 20

        @classmethod
        def set_num_sms(cls, n):
            cls.num_sms = n

        @classmethod
        def get_dispatch_config(cls, ep_size):
            return SimpleNamespace(get_nvl_buffer_size_hint=lambda h, ep: 1024)

        @classmethod
        def get_combine_config(cls, ep_size):
            return SimpleNamespace(get_nvl_buffer_size_hint=lambda h, ep: 1024)

        def __init__(self, group, **kwargs):
            pass

        def destroy(self):
            pass

    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(ElasticBuffer=_FakeElastic, Buffer=_FakeLegacy))
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", 0)
    monkeypatch.setattr(backends_mod, "has_process_group", lambda: False)
    monkeypatch.setattr(backends_mod, "_deepep_env_configured", True)
    monkeypatch.setattr(backends_mod._ElasticBackend, "_resolve_capacity", lambda self, n, k: n)
    monkeypatch.setattr(runtime, "_reserved_sms_provider", backends_mod.resolved_deepep_sms)

    assert runtime.reserved_sms() == 0

    elastic_disp = SimpleNamespace(
        hidden_dim=2816,
        dispatch_group=object(),
        spans_domains=False,
        ep_size=8,
        num_experts=128,
        ep_config=SimpleNamespace(expert_tp_size=1),
    )
    elastic = backends_mod._ElasticBackend(elastic_disp)
    elastic.ensure(256, 8, deterministic=False)
    assert elastic._resolved_num_sms == 24
    assert runtime.reserved_sms() == 24

    backends_mod.free_all_ep_buffers()
    assert runtime.reserved_sms() == 0

    legacy_disp = SimpleNamespace(
        hidden_dim=2816,
        dispatch_group=object(),
        spans_domains=False,
        ep_size=8,
        num_experts=128,
        legacy_sms=80,
        ep_config=SimpleNamespace(expert_tp_size=1),
    )
    legacy = backends_mod._LegacyBackend(legacy_disp)
    monkeypatch.setenv("HALO_OPT_INTRANODE_LEGACY_EP", "1")
    legacy.ensure(256, 8, deterministic=False)
    assert legacy._resolved_num_sms == 80
    assert runtime.reserved_sms() == 80

    backends_mod.free_all_ep_buffers()
    assert runtime.reserved_sms() == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
