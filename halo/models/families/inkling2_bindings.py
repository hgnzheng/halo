"""Guard the Mini graph's model storage and PEFT settings across optimizer steps."""

import torch
from torch._C._dynamo.guards import TensorGuards, dict_version


def adapter_state(adapters):
    return tuple(
        (
            tuple(m.active_adapters),
            bool(m.disable_adapters),
            bool(m.merged),
            tuple(m.scaling.get(a) for a in m.active_adapters),
        )
        for m in adapters
    )


class ReplayBindings:
    """Keep the captured tables and tensors alive. Compare their versions without rebuilding names or shapes."""

    def __init__(self, backbone, adapters):
        modules = tuple(backbone.modules())
        self.states = tuple(vars(m) for m in modules)
        self.state_versions = tuple(map(dict_version, self.states))
        self.training = all(s["training"] for s in self.states)
        self.children = tuple(m._modules for m in modules)
        self.child_versions = tuple(map(dict_version, self.children))
        self.tables = tuple(table for m in modules for table in (m._parameters, m._buffers))
        self.table_versions = tuple(map(dict_version, self.tables))
        self.tensors = tuple(dict.fromkeys(t for table in self.tables for t in table.values() if t is not None))
        self.pointers = tuple(map(torch.Tensor.data_ptr, self.tensors))
        self.frozen = tuple(t for t in self.tensors if not t.requires_grad)
        self.versions = tuple(t._version for t in self.frozen)
        self.geometry = (
            TensorGuards(*self.tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None) if self.tensors else None
        )
        self.adapters = adapters
        self.active = adapter_state(adapters)
        self.mlps = tuple(layer.mlp for layer in backbone.layers)
        self.banks = tuple(getattr(m, "_halo_fp8_experts", None) for m in self.mlps)
        self.standard_train = all(
            type(m).train is torch.nn.Module.train and "train" not in vars(m) for m in modules[1:]
        )

    def already_training(self):
        return (
            self.standard_train
            and self.child_versions == tuple(map(dict_version, self.children))
            and self.training
            and self.state_versions == tuple(map(dict_version, self.states))
        )

    def matches(self):
        if (
            self.table_versions != tuple(map(dict_version, self.tables))
            or self.child_versions != tuple(map(dict_version, self.children))
            or self.pointers != tuple(map(torch.Tensor.data_ptr, self.tensors))
            or any(t._version != version for t, version in zip(self.frozen, self.versions, strict=True))
            or (self.geometry is not None and not self.geometry.check(*self.tensors))
            or self.active != adapter_state(self.adapters)
            or any(
                getattr(m, "_halo_fp8_experts", None) is not bank
                for m, bank in zip(self.mlps, self.banks, strict=True)
            )
        ):
            return False
        # A storage swap via .data need not advance Tensor._version. Replacing
        # a module's whole registration dictionary need not mutate the old one.
        versions = tuple(map(dict_version, self.states))
        if versions == self.state_versions:
            return True
        tables = iter(self.tables)
        if not all(
            s["_modules"] is c and s["_parameters"] is next(tables) and s["_buffers"] is next(tables)
            for s, c in zip(self.states, self.children, strict=True)
        ):
            return False
        if self.training != all(s["training"] for s in self.states):
            return False
        self.standard_train &= all("train" not in s for s in self.states[1:])
        self.state_versions = versions
        return True
