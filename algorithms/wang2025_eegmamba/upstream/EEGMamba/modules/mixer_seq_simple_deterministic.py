# Copy of mixer_seq_simple.py for bit-exact deterministic runs.
# Changes vs. mixer_seq_simple.py:
#   - Does not import mamba_ssm at all (no Triton / CUDA extension kernels are used).
#   - Mamba2 comes from modules.mamba2_deterministic (pure PyTorch, same parameters).
#   - RMSNorm and Block are pure-PyTorch equivalents of mamba_ssm's (same parameter names), and the fused Triton
#     add+norm path is not available: fused_add_norm must be False (the result is mathematically identical).
#   - Only what EEGMamba uses is kept: Mamba2 mixers, no attention layers, no MLP (d_intermediate == 0).
# The bidirectional flip between layers in MixerModel.forward is kept exactly as upstream.
import copy
from functools import partial
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from modules.mamba2_deterministic import Mamba2


class RMSNorm(nn.Module):
    """Same parameters as mamba_ssm.ops.triton.layer_norm.RMSNorm (weight only); math in fp32 like the kernel."""

    def __init__(self, hidden_size, eps=1e-5, device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.weight)

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x * rstd * self.weight.float()).to(dtype)


class Block(nn.Module):
    """mamba_ssm.modules.block.Block, unfused path only, without MLP. Add -> RMSNorm -> Mixer."""

    def __init__(self, dim, mixer_cls, norm_cls, residual_in_fp32=False):
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.norm = norm_cls(dim)  # created before the mixer, as upstream (same RNG consumption)
        self.mixer = mixer_cls(dim)
        self.mlp = None

    def forward(self, hidden_states: Tensor, residual: Optional[Tensor] = None, inference_params=None,
                **mixer_kwargs):
        residual = (hidden_states + residual) if residual is not None else hidden_states
        hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)
        hidden_states = self.mixer(hidden_states, inference_params=inference_params, **mixer_kwargs)
        return hidden_states, residual


def create_block(
    d_model,
    d_intermediate,
    ssm_cfg=None,
    attn_layer_idx=None,
    attn_cfg=None,
    norm_epsilon=1e-5,
    rms_norm=False,
    residual_in_fp32=False,
    fused_add_norm=False,
    layer_idx=None,
    device=None,
    dtype=None,
):
    if fused_add_norm:
        raise ValueError("fused_add_norm uses Triton kernels; the deterministic version requires fused_add_norm=False")
    if attn_layer_idx:
        raise NotImplementedError("Attention layers are not used by EEGMamba and are not implemented here")
    if d_intermediate != 0:
        raise NotImplementedError("MLP blocks (d_intermediate > 0) are not used by EEGMamba and are not implemented")
    if not rms_norm:
        raise NotImplementedError("EEGMamba uses RMSNorm (rms_norm=True)")
    factory_kwargs = {"device": device, "dtype": dtype}
    ssm_cfg = copy.deepcopy(ssm_cfg) if ssm_cfg is not None else {}
    ssm_layer = ssm_cfg.pop("layer", "Mamba1")
    if ssm_layer != "Mamba2":
        raise NotImplementedError("Only Mamba2 is implemented in the deterministic version")
    mixer_cls = partial(Mamba2, layer_idx=layer_idx, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(RMSNorm, eps=norm_epsilon, **factory_kwargs)
    block = Block(d_model, mixer_cls, norm_cls=norm_cls, residual_in_fp32=residual_in_fp32)
    block.layer_idx = layer_idx
    return block


class MixerModel(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layer: int,
        d_intermediate: int,
        ssm_cfg=None,
        attn_layer_idx=None,
        attn_cfg=None,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = False,
        initializer_cfg=None,
        fused_add_norm=False,
        residual_in_fp32=False,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        if fused_add_norm:
            raise ValueError("fused_add_norm uses Triton kernels; the deterministic version requires "
                             "fused_add_norm=False")
        self.fused_add_norm = False

        self.layers = nn.ModuleList(
            [
                create_block(
                    d_model,
                    d_intermediate=d_intermediate,
                    ssm_cfg=ssm_cfg,
                    attn_layer_idx=attn_layer_idx,
                    attn_cfg=attn_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=False,
                    layer_idx=i,
                    **factory_kwargs,
                )
                for i in range(n_layer)
            ]
        )

        self.norm_f = RMSNorm(d_model, eps=norm_epsilon, **factory_kwargs)

    def forward(self, hidden_states, inference_params=None, **mixer_kwargs):
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states, residual, inference_params=inference_params, **mixer_kwargs
            )
            hidden_states = hidden_states.flip(1)
            residual = residual.flip(1)
        residual = (hidden_states + residual) if residual is not None else hidden_states
        hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        return hidden_states
