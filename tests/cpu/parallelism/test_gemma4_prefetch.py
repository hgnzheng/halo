"""Check Gemma FSDP2 prefetch and gradient presence on a real CPU process group."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from halo.distributed import fsdp
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model


@pytest.mark.parametrize("static_text", (True, False))
def test_gemma4_prefetch_and_presence(tmp_path, monkeypatch, static_text):
    monkeypatch.delenv("HALO_OPT_GEMMA4_STATIC_TEXT_ONLY", raising=False)
    monkeypatch.setenv("HALO_OPT_FSDP2_PREFETCH", "1")
    monkeypatch.setenv("HALO_OPT_FSDP2_UNIT_COALESCING", "1")
    monkeypatch.setenv("HALO_OPT_GEMMA4_FSDP_UNIT_LAYERS", "0")
    monkeypatch.setenv("HALO_OPT_FSDP2_ISOLATE_MEDIA_TOWERS", "0")
    torch.manual_seed(13)
    model = tiny_family_model(
        TINY_MOE_VLM_FAMILIES["gemma4"],
        overrides={"num_hidden_layers": 30, "hidden_size_per_layer_input": 0, "tie_word_embeddings": True},
    ).train()
    model._halo_gemma4_text_only = static_text
    ids = torch.tensor([[4, 7, 10, 12, 19, 20]])

    def step():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        logits.sum().backward()
        return logits.detach(), fsdp.to_local(model.get_input_embeddings().weight.grad).detach().clone()

    expected = step()
    model.zero_grad(set_to_none=True)
    links = []
    prefetch = fsdp.FSDPModule.set_modules_to_forward_prefetch

    def install(module, targets):
        links.append((module, *targets))
        return prefetch(module, targets)

    dist.init_process_group("gloo", rank=0, world_size=1, init_method=(tmp_path / "pg").as_uri())
    try:
        mesh = init_device_mesh("cpu", (1,))
        with (
            patch.object(fsdp.FSDPModule, "set_modules_to_forward_prefetch", install),
            patch.object(fsdp, "_agree_unsharded_grad_presence", wraps=fsdp._agree_unsharded_grad_presence) as agree,
        ):
            fsdp.apply_fsdp2_per_layer(model, mesh, fsdp.MixedPrecisionPolicy(), False, fsdp.IdentityParamSet())
            layers = model.model.language_model.layers
            assert len(links) == 5 + int(static_text)
            if static_text:
                assert links[0] == (model, model.model)
            assert [target for _, target in links if target is not model.model] == list(layers)[::6]
            torch.testing.assert_close(step(), expected, rtol=0, atol=0)
            assert (agree.call_count == 0) == static_text
            assert all(p.grad is None for p in model.model.vision_tower.parameters())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
