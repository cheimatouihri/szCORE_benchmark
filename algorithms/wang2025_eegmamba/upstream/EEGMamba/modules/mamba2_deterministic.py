# Pure-PyTorch, deterministic re-implementation of mamba_ssm 2.2.2's Mamba2 layer (mamba_ssm/modules/mamba2.py),
# restricted to what EEGMamba uses (training/eval forward, no inference cache, no tensor parallelism, ngroups >= 1,
# no gated-MLP split, rmsnorm=True, norm_before_gate=False, dt_limit=(0, inf), D_has_hdim=False).
#
# Why: upstream Mamba2 runs Triton kernels whose backward pass accumulates gradients with tl.atomic_add
# (ssd_chunk_scan.py, ssd_chunk_state.py, ssd_combined.py) and whose block sizes are picked by @triton.autotune from
# run-time timings, plus the causal_conv1d CUDA kernel. Neither is covered by torch.use_deterministic_algorithms().
# This module replaces them with ordinary PyTorch ops that have deterministic CUDA implementations:
#   - the causal depthwise conv is written as a sum of d_conv shifted element-wise products,
#   - the SSD scan is computed in its exact quadratic ("attention-like") form,
#   - segment sums of dt*A are computed as a matmul with a constant 0/1 mask (no cumsum, no subtraction of cumsums),
#   - head/group broadcasting uses expand (backward = deterministic reduction), never index-based ops.
#
# The parameter names, shapes and creation order are identical to mamba_ssm.modules.mamba2.Mamba2, so
#   * the pretrained EEGMamba state_dict loads without any key remapping, and
#   * the global RNG is consumed exactly as by the upstream layer (later inits, e.g. the classifier, are unchanged).
# The math is the same as the upstream kernel; results differ from it only by floating-point rounding (~1e-6 rel.).
#
# Cost: memory and compute are O(L^2) per head instead of O(L * chunk). For EEGMamba on CHB-MIT, L = 16 ch * 10
# patches = 160 < the upstream chunk_size (256), so the upstream kernel itself works on a single chunk.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


_SEGSUM_MASK_CACHE = {}


def _segsum_mask(T, device, dtype):
    """(T, T*T) 0/1 matrix M with M[k, i*T + j] = 1 iff j < k <= i."""
    key = (T, device, dtype)
    if key not in _SEGSUM_MASK_CACHE:
        k = torch.arange(T, device=device)[:, None, None]
        i = torch.arange(T, device=device)[None, :, None]
        j = torch.arange(T, device=device)[None, None, :]
        _SEGSUM_MASK_CACHE[key] = ((j < k) & (k <= i)).to(dtype).reshape(T, T * T)
    return _SEGSUM_MASK_CACHE[key]


def segsum(a):
    """a: (..., T) -> (..., T, T) with out[..., i, j] = sum_{k=j+1..i} a[..., k] (0 where j >= i).

    Exact segment sums (no difference of cumulative sums, hence no cancellation), computed with a single matmul.
    """
    T = a.shape[-1]
    lead = a.shape[:-1]
    out = a.reshape(-1, T) @ _segsum_mask(T, a.device, a.dtype)
    return out.reshape(*lead, T, T)


def ssd_quadratic(x, dt, A, B, C, D):
    """Mamba2 SSD, single sequence, zero initial state, exact quadratic form.

    x: (b, l, h, p)  dt: (b, l, h) (already softplus'ed)  A: (h,)  B, C: (b, l, g, n)  D: (h,)
    y[t] = sum_{s<=t} (C_t . B_s) * exp(sum_{k=s+1..t} dt_k A) * dt_s * x_s  +  D * x_t
    """
    b, l, h, p = x.shape
    g = B.shape[2]
    a = rearrange(dt * A, "b l h -> b h l")
    causal = torch.ones(l, l, dtype=torch.bool, device=x.device).tril()
    decay = torch.exp(segsum(a)) * causal  # (b, h, l, s); upper triangle: exp(0) * 0 = 0, no inf/NaN anywhere
    CB = torch.einsum("blgn,bsgn->bgls", C, B)  # (b, g, l, s)
    W = rearrange(decay, "b (g r) l s -> b g r l s", g=g) * CB[:, :, None]  # broadcast over heads in a group
    W = rearrange(W, "b g r l s -> b (g r) l s")
    xdt = x * dt[..., None]
    y = torch.einsum("bhls,bshp->blhp", W, xdt)
    return y + x * D[None, None, :, None]


def causal_depthwise_conv1d(x, weight, bias):
    """x: (b, d, l), weight: (d, w), bias: (d,) -> (b, d, l). Same as causal_conv1d_ref / Conv1d(pad=w-1)[..., :l]."""
    w = weight.shape[-1]
    l = x.shape[-1]
    xp = F.pad(x, (w - 1, 0))
    out = bias[None, :, None] if bias is not None else 0
    for k in range(w):
        out = out + weight[None, :, k, None] * xp[:, :, k:k + l]
    return out


class RMSNormGated(nn.Module):
    """Same parameters as mamba_ssm.ops.triton.layernorm_gated.RMSNorm; math of its rms_norm_ref (upcast=True)."""

    def __init__(self, hidden_size, eps=1e-5, group_size=None, norm_before_gate=True, device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.weight)

    def forward(self, x, z=None):
        dtype = x.dtype
        x = x.float()
        z = z.float() if z is not None else None
        if z is not None and not self.norm_before_gate:
            x = x * F.silu(z)
        group_size = x.shape[-1] if self.group_size is None else self.group_size
        xg = rearrange(x, "... (g d) -> ... g d", d=group_size)
        rstd = torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + self.eps)
        out = rearrange(xg * rstd, "... g d -> ... (g d)") * self.weight.float()
        if z is not None and self.norm_before_gate:
            out = out * F.silu(z)
        return out.to(dtype)


class Mamba2(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        conv_init=None,
        expand=2,
        headdim=64,
        d_ssm=None,
        ngroups=1,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        bias=False,
        conv_bias=True,
        chunk_size=256,  # unused (kept for config compatibility)
        use_mem_eff_path=True,  # unused (kept for config compatibility)
        layer_idx=None,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        if D_has_hdim or not rmsnorm or norm_before_gate or dt_limit != (0.0, float("inf")):
            raise NotImplementedError("Only the configuration used by EEGMamba is implemented")
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.expand = expand
        self.d_inner = self.expand * self.d_model
        self.headdim = headdim
        self.d_ssm = self.d_inner if d_ssm is None else d_ssm
        if self.d_ssm != self.d_inner:
            raise NotImplementedError("d_ssm != d_inner (gated-MLP split) is not implemented")
        self.ngroups = ngroups
        assert self.d_ssm % self.headdim == 0
        self.nheads = self.d_ssm // self.headdim
        assert self.nheads % self.ngroups == 0
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.dt_limit = dt_limit
        self.activation = "silu"
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx

        # Parameter creation order below matches mamba_ssm 2.2.2 exactly (same RNG consumption).
        # Order: [z, x, B, C, dt]
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=bias, **factory_kwargs)

        conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv - 1,
            **factory_kwargs,
        )
        if self.conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)

        self.act = nn.SiLU()

        dt = torch.exp(
            torch.rand(self.nheads, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        assert A_init_range[0] > 0 and A_init_range[1] >= A_init_range[0]
        A = torch.empty(self.nheads, dtype=torch.float32, device=device).uniform_(*A_init_range)
        A_log = torch.log(A).to(dtype=dtype)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.nheads, device=device))
        self.D._no_weight_decay = True

        self.norm = RMSNormGated(self.d_ssm, eps=1e-5, norm_before_gate=self.norm_before_gate,
                                 group_size=self.d_ssm // ngroups, **factory_kwargs)

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def forward(self, u, inference_params=None, **kwargs):
        if inference_params is not None or kwargs.get("seqlen") is not None or kwargs.get("seq_idx") is not None \
                or kwargs.get("cu_seqlens") is not None:
            raise NotImplementedError("Only plain (batch, seqlen, dim) training/eval forward is implemented")
        zxbcdt = self.in_proj(u)  # (B, L, d_in_proj)
        A = -torch.exp(self.A_log.float())  # (nheads,)
        z, xBC, dt = torch.split(
            zxbcdt, [self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state, self.nheads], dim=-1
        )
        xBC = causal_depthwise_conv1d(
            rearrange(xBC, "b l d -> b d l"), rearrange(self.conv1d.weight, "d 1 w -> d w"), self.conv1d.bias
        )
        xBC = rearrange(self.act(xBC), "b d l -> b l d")
        x, B, C = torch.split(xBC, [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias.float())
        y = ssd_quadratic(
            rearrange(x, "b l (h p) -> b l h p", p=self.headdim).float(),
            dt,
            A,
            rearrange(B, "b l (g n) -> b l g n", g=self.ngroups).float(),
            rearrange(C, "b l (g n) -> b l g n", g=self.ngroups).float(),
            self.D.float(),
        )
        y = rearrange(y, "b l h p -> b l (h p)").to(u.dtype)
        y = self.norm(y, z)
        return self.out_proj(y)
