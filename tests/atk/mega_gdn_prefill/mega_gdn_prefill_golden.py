"""Two golden implementations for mega_gdn_prefill.

Public functions:

* ``mega_gdn_prefill_golden``: original readable mathematical
  golden. It expands projection, split, gating and normalization logic.
* ``mega_gdn_prefill_vllm``: strict vLLM execution path. It calls
  the same Triton/ACLNN/FLA kernels used by vLLM-ascend.

Both functions share the same inputs, outputs and in-place state-cache
semantics. The original implementation deliberately keeps the interface
general enough to accept a support range that is still to be decided:

* packed multi-request prefill via query_start_loc;
* independent Q/K and V head dimensions;
* configurable convolution/L cache storage width;
* runtime selectable supported activation dtype.

The caller supplies the normalized projection input x. The operation sequence is:
  QKVZ and BA projections -> QKVZ+BA split
  -> causal conv -> gating -> gather -> chunk GatedDeltaRule
  -> scatter -> gated RMSNorm -> out projection.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


GDNBackend = Literal["builtin", "recurrent"]
_FLA_CHUNK_SIZE = 32


@dataclass(frozen=True)
class GDNBlockWeights:
    qkvz: torch.Tensor
    qkvz_scale: torch.Tensor | None
    ba: torch.Tensor
    conv: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    gated_norm: torch.Tensor
    out_proj: torch.Tensor
    out_proj_scale: torch.Tensor | None
    ba_scale: torch.Tensor | None = None


@dataclass(frozen=True)
class GDNBlockIntermediates:
    qkvz: torch.Tensor
    z: torch.Tensor
    b: torch.Tensor
    a: torch.Tensor
    mixed_qkv: torch.Tensor
    conv_out: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    initial_state: torch.Tensor
    core_attn_out: torch.Tensor
    gated_norm_out: torch.Tensor
    attention_out: torch.Tensor


@dataclass(frozen=True)
class GDNBlockOutput:
    attention_out: torch.Tensor
    intermediates: GDNBlockIntermediates | None = None


def _require_npu_ops():
    try:
        import torch_npu  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "NPU execution requires torch_npu; use --device cpu only for small "
            "semantic checks with --gdn-backend recurrent."
        ) from exc
    return torch_npu


def _dynamic_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.device.type == "npu":
        torch_npu = _require_npu_ops()
        quantized, scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        if scale.dim() == 2 and scale.shape[-1] == 1:
            scale = scale.squeeze(-1)
        return quantized, scale

    scale = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    quantized = torch.round(x.float() / scale).clamp(-128, 127).to(torch.int8)
    return quantized, scale.squeeze(-1)


def _quant_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """W8A8 dynamic GEMM: x[T,I] @ weight[I,J] -> [T,J]."""
    quantized, pertoken_scale = _dynamic_quant_int8(x)
    if x.device.type == "npu":
        torch_npu = _require_npu_ops()
        return torch_npu.npu_quant_matmul(
            quantized,
            weight,
            weight_scale,
            pertoken_scale=pertoken_scale,
            output_dtype=x.dtype,
        )
    dequantized = quantized.float() * pertoken_scale[:, None]
    return (dequantized @ weight.float() * weight_scale.float()[None, :]).to(x.dtype)


def _projection(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor | None,
) -> torch.Tensor:
    if weight.dtype == torch.int8:
        if scale is None:
            raise ValueError("INT8 projection requires a weight scale")
        return _quant_matmul(x, weight, scale)
    return torch.matmul(x, weight.T)


def _split_qkvzba(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    qkvz_layout: str,
) -> tuple[torch.Tensor, ...]:
    """Split flat or interleaved Qwen3.x QKVZ/BA projection outputs."""
    tokens = qkvz.shape[0]
    heads_per_qk = num_v_heads // num_k_heads
    value_width_per_qk = heads_per_qk * head_v_dim
    if qkvz_layout == "flat":
        q_dim = num_k_heads * head_k_dim
        v_dim = num_v_heads * head_v_dim
        mixed_qkvz, z_flat = qkvz.split((2 * q_dim + v_dim, v_dim), dim=-1)
        qkv_flat = mixed_qkvz
        q_flat, k_flat, v_flat = qkv_flat.split(
            (q_dim, q_dim, v_dim),
            dim=-1,
        )
        b, a = ba.chunk(2, dim=-1)
        q = q_flat.reshape(tokens, num_k_heads, head_k_dim)
        k = k_flat.reshape(tokens, num_k_heads, head_k_dim)
        v = v_flat.reshape(tokens, num_v_heads, head_v_dim)
        z = z_flat.reshape(tokens, num_v_heads, head_v_dim)
        mixed_qkv = qkv_flat
    elif qkvz_layout == "interleaved":
        qkvz_width_per_qk = 2 * head_k_dim + 2 * value_width_per_qk
        qkvz_heads = qkvz.reshape(tokens, num_k_heads, qkvz_width_per_qk)
        q = qkvz_heads[..., :head_k_dim]
        k = qkvz_heads[..., head_k_dim : 2 * head_k_dim]
        v_start = 2 * head_k_dim
        z_start = v_start + value_width_per_qk
        v = qkvz_heads[..., v_start:z_start]
        z = qkvz_heads[..., z_start:]
        ba_heads = ba.reshape(tokens, num_k_heads, 2, heads_per_qk)
        b = ba_heads[:, :, 0, :].reshape(tokens, num_v_heads)
        a = ba_heads[:, :, 1, :].reshape(tokens, num_v_heads)
        q_flat = q.reshape(tokens, num_k_heads * head_k_dim)
        k_flat = k.reshape(tokens, num_k_heads * head_k_dim)
        v_flat = v.reshape(tokens, num_v_heads * head_v_dim)
        mixed_qkv = torch.cat((q_flat, k_flat, v_flat), dim=-1)
        z = z.reshape(tokens, num_v_heads, head_v_dim)
    else:
        raise ValueError(f"Unsupported qkvz_layout: {qkvz_layout}")

    return q, k, v, z, b, a, mixed_qkv


def _normalized_sequence_lengths(query_start_loc: torch.Tensor) -> list[int]:
    qsl = query_start_loc.to(dtype=torch.int64, device="cpu").tolist()
    lengths = [int(right - left) for left, right in zip(qsl[:-1], qsl[1:])]
    if qsl and qsl[0] != 0:
        raise ValueError("query_start_loc must start at 0")
    if any(length < 0 for length in lengths):
        raise ValueError("query_start_loc must be non-decreasing")
    return lengths


def _causal_conv_packed(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> torch.Tensor:
    """Packed-request causal conv + SiLU with state gather/scatter.

    cache[:, :W-1, :] is the semantic convolution history. Any cache storage
    after W-1 is preserved for the caller's speculative/graph layout policy.
    """
    width = conv_weight.shape[0]
    history_len = width - 1
    lengths = _normalized_sequence_lengths(query_start_loc)
    history = conv_cache.index_select(0, state_indices)[:, :history_len].clone()
    history[~has_initial_state] = 0
    outputs: list[torch.Tensor] = []
    new_history: list[torch.Tensor] = []
    offset = 0

    kernel = conv_weight.transpose(0, 1).unsqueeze(1)
    for seq_idx, length in enumerate(lengths):
        current = mixed_qkv[offset : offset + length]
        full = torch.cat((history[seq_idx], current), dim=0)
        output = F.conv1d(
            full.transpose(0, 1).unsqueeze(0),
            kernel,
            groups=mixed_qkv.shape[1],
        )
        outputs.append(F.silu(output.squeeze(0).transpose(0, 1)))
        new_history.append(full[-history_len:] if history_len else full[:0])
        offset += length

    if history_len and new_history:
        conv_cache[:, :history_len].index_copy_(
            0,
            state_indices,
            torch.stack(new_history).to(conv_cache.dtype),
        )
    return torch.cat(outputs, dim=0)


def _l2_normalize_last(x: torch.Tensor) -> torch.Tensor:
    x_fp32 = x.float()
    inv_norm = torch.rsqrt(x_fp32.square().sum(dim=-1, keepdim=True).clamp_min(1e-12))
    return (x_fp32 * inv_norm).to(x.dtype)


def _recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    lengths: list[int],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(T*V*Dv*Dk) mathematical reference for packed sequences."""
    tokens, num_k_heads, _ = q.shape
    num_v_heads = v.shape[1]
    heads_per_qk = num_v_heads // num_k_heads
    q_norm = _l2_normalize_last(q).float()
    k_norm = _l2_normalize_last(k).float()
    state = initial_state.float().clone()
    output = torch.empty_like(v, dtype=torch.float32)
    token_offset = 0

    for seq_idx, length in enumerate(lengths):
        for token_idx in range(token_offset, token_offset + length):
            for value_head in range(num_v_heads):
                key_head = value_head // heads_per_qk
                q_t = q_norm[token_idx, key_head]
                k_t = k_norm[token_idx, key_head]
                v_t = v[token_idx, value_head].float()
                decay = torch.exp(g[token_idx, value_head])
                prior = decay * state[seq_idx, value_head]
                correction = prior @ k_t
                state[seq_idx, value_head] = (
                    prior
                    + beta[token_idx, value_head].float()
                    * k_t[None, :]
                    * (v_t - correction)[:, None]
                )
                output[token_idx, value_head] = (
                    scale * (state[seq_idx, value_head] @ q_t)
                )
        token_offset += length
    return output.to(v.dtype), state


def _chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    backend: GDNBackend,
) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = _normalized_sequence_lengths(query_start_loc)
    scale = k.shape[-1] ** -0.5
    if backend == "builtin" and q.device.type == "npu":
        torch_npu = _require_npu_ops()
        if hasattr(torch_npu, "npu_chunk_gated_delta_rule"):
            actual_seq_lengths = torch.tensor(lengths, dtype=torch.int32, device=q.device)
            return torch_npu.npu_chunk_gated_delta_rule(
                _l2_normalize_last(q),
                _l2_normalize_last(k),
                v,
                beta=beta,
                initial_state=initial_state.to(v.dtype),
                actual_seq_lengths=actual_seq_lengths,
                scale=scale,
                g=g.float(),
            )

        try:
            from fla_npu.ops import ascendc
        except ImportError as exc:
            raise RuntimeError(
                "No NPU chunk-GDN backend is available. Install the target "
                "FLA-NPU/CANN pair or use a small recurrent check."
            ) from exc
        if not hasattr(ascendc, "chunk_gated_delta_rule_fwd"):
            raise RuntimeError("fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd is unavailable")

        cu_seqlens = query_start_loc.to(torch.int64).cpu().tolist()
        chunk_indices: list[int] = []
        for sequence, length in enumerate(lengths):
            for local_chunk in range(math.ceil(length / _FLA_CHUNK_SIZE)):
                chunk_indices.extend((sequence, local_chunk))
        output, final_state, *_ = ascendc.chunk_gated_delta_rule_fwd(
            q.transpose(0, 1).unsqueeze(0).contiguous(),
            k.transpose(0, 1).unsqueeze(0).contiguous(),
            v.transpose(0, 1).unsqueeze(0).contiguous(),
            g.float().unsqueeze(0),
            b.unsqueeze(0).contiguous(),
            initial_state=initial_state,
            output_final_state=True,
            chunk_size=_FLA_CHUNK_SIZE,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            layout="BNSD",
            use_exp2=False,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            disable_recompute=False,
            state_v_first=True,
        )
        if output.ndim == 4:
            output = output.squeeze(0)
        return output.contiguous(), final_state
    return _recurrent_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        lengths,
        scale,
    )


def _gated_rms_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    x_fp32 = x.float()
    rstd = torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * rstd * weight.float() * F.silu(z.float())).to(x.dtype)


def _validate_projection(
    name: str, weight: torch.Tensor, scale: torch.Tensor | None,
    in_features: int, out_features: int,
) -> None:
    if weight.dtype == torch.int8:
        shape, dtype = (in_features, out_features), torch.int8
        if scale is None or scale.dtype != torch.bfloat16 or scale.shape != (out_features,):
            raise ValueError(f"{name} quantization requires a BF16 scale of shape ({out_features},)")
    else:
        shape, dtype = (out_features, in_features), torch.bfloat16
    if weight.dtype != dtype or weight.shape != shape:
        raise ValueError(f"{name} weight must have dtype {dtype} and shape {shape}")



def _validate_inputs(
    x: torch.Tensor,
    weights: GDNBlockWeights,
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    k_heads: int,
    v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[int, int, int]:
    if x.ndim != 2:
        raise ValueError("projection input x must have shape [T,H]")
    tokens, hidden = x.shape
    num_requests = state_indices.numel()
    if k_heads <= 0 or v_heads <= 0 or v_heads % k_heads:
        raise ValueError("num_v_heads must be a positive multiple of num_k_heads")
    if head_k_dim <= 0 or head_v_dim <= 0:
        raise ValueError("head_k_dim and head_v_dim must be positive")
    if state_indices.shape != (num_requests,) or has_initial_state.shape != (num_requests,):
        raise ValueError("state_indices and has_initial_state must have shape [N]")
    if has_initial_state.dtype != torch.bool:
        raise TypeError("has_initial_state must be bool")
    if query_start_loc.shape != (num_requests + 1,):
        raise ValueError("query_start_loc must have shape [N+1]")
    lengths = _normalized_sequence_lengths(query_start_loc)
    if sum(lengths) != tokens:
        raise ValueError("query_start_loc[-1] must equal T")

    conv_width = weights.conv.shape[0]
    conv_channels = weights.conv.shape[1]
    qkv_channels = 2 * k_heads * head_k_dim + v_heads * head_v_dim
    value_width = v_heads * head_v_dim
    _validate_projection("qkvz", weights.qkvz, weights.qkvz_scale, hidden, qkv_channels + value_width)
    _validate_projection("ba", weights.ba, weights.ba_scale, hidden, 2 * v_heads)
    _validate_projection("out_proj", weights.out_proj, weights.out_proj_scale, value_width, hidden)
    if conv_width < 2 or conv_channels != qkv_channels:
        raise ValueError("conv must have shape [W,C], with W >= 2")
    if weights.a_log.shape != (v_heads,) or weights.dt_bias.shape != (v_heads,):
        raise ValueError("a_log and dt_bias must have shape [V]")
    if weights.gated_norm.shape != (head_v_dim,):
        raise ValueError("gated_norm must have shape [Dv]")
    if conv_cache.ndim != 3 or conv_cache.shape[1] < conv_width - 1:
        raise ValueError("conv_cache must have shape [M,L,C], with L >= W-1")
    if conv_cache.shape[2] != qkv_channels:
        raise ValueError("conv_cache channel count must equal C")
    if ssm_cache.shape[1:] != (v_heads, head_v_dim, head_k_dim):
        raise ValueError("ssm_cache must have shape [M,V,Dv,Dk]")
    if ssm_cache.shape[0] != conv_cache.shape[0]:
        raise ValueError("conv_cache and ssm_cache must have the same M")
    if state_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("state_indices must be int32 or int64")
    return tokens, hidden, conv_width


@torch.no_grad()
def mega_gdn_prefill_golden(
    x: torch.Tensor,
    weights: GDNBlockWeights,
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    qkvz_layout: str = "flat",
    gdn_backend: GDNBackend = "builtin",
    return_intermediates: bool = False,
) -> GDNBlockOutput:
    """Execute the composite golden and update cache slots in place."""
    _validate_inputs(
        x,
        weights,
        conv_cache,
        ssm_cache,
        state_indices,
        has_initial_state,
        query_start_loc,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
    )
    if x.device.type == "cpu":
        # CPU index_copy_ requires int64 slot indices.
        state_indices = state_indices.to(torch.int64)
    qkvz = _projection(x, weights.qkvz, weights.qkvz_scale)
    ba = _projection(x, weights.ba, weights.ba_scale)
    _, _, _, z, b, a, mixed_qkv = _split_qkvzba(
        qkvz,
        ba,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        qkvz_layout,
    )

    conv_out = _causal_conv_packed(
        mixed_qkv,
        weights.conv,
        conv_cache,
        state_indices,
        has_initial_state,
        query_start_loc,
    )
    key_width = num_k_heads * head_k_dim
    q = conv_out[:, :key_width].reshape(-1, num_k_heads, head_k_dim).contiguous()
    k = (
        conv_out[:, key_width : 2 * key_width]
        .reshape(-1, num_k_heads, head_k_dim)
        .contiguous()
    )
    v = conv_out[:, 2 * key_width :].reshape(-1, num_v_heads, head_v_dim).contiguous()

    g = -torch.exp(weights.a_log.float()) * F.softplus(
        a.float() + weights.dt_bias.float()
    )
    beta = torch.sigmoid(b.float()).to(b.dtype)

    initial_state = ssm_cache.index_select(0, state_indices).clone()
    initial_state[~has_initial_state] = 0
    core_attn_out, final_state = _chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        b,
        beta,
        initial_state,
        query_start_loc,
        gdn_backend,
    )
    ssm_cache.index_copy_(0, state_indices, final_state.to(ssm_cache.dtype))

    gated_norm_out = _gated_rms_norm(
        core_attn_out,
        z,
        weights.gated_norm,
        eps,
    )
    attention_out = _projection(
        gated_norm_out.reshape(gated_norm_out.shape[0], -1).to(torch.bfloat16),
        weights.out_proj, weights.out_proj_scale,
    )

    intermediates = None
    if return_intermediates:
        intermediates = GDNBlockIntermediates(
            qkvz=qkvz,
            z=z,
            b=b,
            a=a,
            mixed_qkv=mixed_qkv,
            conv_out=conv_out,
            g=g,
            beta=beta,
            initial_state=initial_state,
            core_attn_out=core_attn_out,
            gated_norm_out=gated_norm_out,
            attention_out=attention_out,
        )
    return GDNBlockOutput(
        attention_out=attention_out,
        intermediates=intermediates,
    )


@torch.no_grad()
def mega_gdn_prefill_vllm(
    x: torch.Tensor,
    weights: GDNBlockWeights,
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    qkvz_layout: str = "flat",
    return_intermediates: bool = False,
) -> GDNBlockOutput:
    """Strict vLLM-ascend path using the same kernels as production.

    The projections are explicit. Split, gating, state I/O, convolution,
    chunk-GDN and gated RMSNorm use the vLLM/FLA implementations.
    """
    from fla_npu.ops import ascendc

    from exact_vllm.fused_gdn_gating import fused_gdn_gating_patch
    from exact_vllm.fused_qkvzba_split_reshape import (
        fused_qkvzba_split_reshape_cat,
    )
    from exact_vllm.layernorm_gated import layer_norm_fwd_npu
    from exact_vllm.state_index import gather_ssm_states, scatter_ssm_states_

    if x.device.type != "npu":
        raise RuntimeError("mega_gdn_prefill_vllm requires an NPU tensor")
    _validate_inputs(
        x,
        weights,
        conv_cache,
        ssm_cache,
        state_indices,
        has_initial_state,
        query_start_loc,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
    )

    # 1. QKVZ and BA projections.
    qkvz = _projection(x, weights.qkvz, weights.qkvz_scale)
    ba = _projection(x, weights.ba, weights.ba_scale)

    # 2. flat layout uses slices; interleaved layout uses the fused kernel.
    if qkvz_layout == "interleaved":
        mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat(
            qkvz,
            ba,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
        )
    else:
        _, _, _, z, b, a, mixed_qkv = _split_qkvzba(
            qkvz,
            ba,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            qkvz_layout,
        )

    # 3. FLA causal convolution and fused gating.
    conv_hf = ascendc.causal_conv1d_fn(
        mixed_qkv,
        weights.conv,
        None,
        conv_states=conv_cache,
        query_start_loc=query_start_loc,
        cache_indices=state_indices,
        has_initial_state=has_initial_state,
        activation="silu",
        head_num=2 * num_k_heads + num_v_heads,
    )
    g, beta = fused_gdn_gating_patch(
        weights.a_log,
        a.contiguous(),
        b.contiguous(),
        weights.dt_bias,
    )
    initial_state = gather_ssm_states(
        ssm_cache,
        state_indices,
        has_initial_state,
        output_dtype=x.dtype,
    )

    # 4. Exact vLLM state-major Q/K/V views and FLA chunk-GDN.
    q_hf, k_hf, v_hf = conv_hf.split(
        (num_k_heads, num_k_heads, num_v_heads),
        dim=0,
    )
    q = q_hf.transpose(0, 1).unsqueeze(0)
    k = k_hf.transpose(0, 1).unsqueeze(0)
    v = v_hf.transpose(0, 1).unsqueeze(0)
    lengths = _normalized_sequence_lengths(query_start_loc)
    cu_seqlens = query_start_loc.to(torch.int64).cpu().tolist()
    chunk_indices: list[int] = []
    for sequence, length in enumerate(lengths):
        for local_chunk in range(math.ceil(length / _FLA_CHUNK_SIZE)):
            chunk_indices.extend((sequence, local_chunk))
    core_raw, final_state, *_ = ascendc.chunk_gated_delta_rule_fwd(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        g,
        b.unsqueeze(0).contiguous(),
        initial_state=initial_state,
        output_final_state=True,
        chunk_size=_FLA_CHUNK_SIZE,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=head_k_dim**-0.5,
        layout="BNSD",
        use_exp2=False,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=False,
        disable_recompute=False,
        state_v_first=True,
    )
    if core_raw.ndim == 4:
        if core_raw.shape[1] == x.shape[0] and core_raw.shape[2] == num_v_heads:
            core_raw = core_raw.squeeze(0)
        elif core_raw.shape[1] == num_v_heads and core_raw.shape[2] == x.shape[0]:
            core_raw = core_raw.squeeze(0).transpose(0, 1)
        else:
            raise RuntimeError(f"unexpected chunk output shape: {tuple(core_raw.shape)}")

    # 5. State scatter and TensorMove into vLLM's preallocated output.
    scatter_ssm_states_(
        ssm_cache,
        state_indices,
        final_state.to(ssm_cache.dtype),
    )
    core_attn_out = torch.empty_like(core_raw)
    core_attn_out[:] = core_raw

    # 6. Exact gated RMSNorm and output projection.
    gated_flat, _, _ = layer_norm_fwd_npu(
        core_attn_out.reshape(-1, head_v_dim),
        weights.gated_norm,
        None,
        eps,
        z=z.reshape(-1, head_v_dim),
        group_size=None,
        norm_before_gate=True,
        is_rms_norm=True,
        activation="silu",
    )
    attention_out = _projection(
        gated_flat.reshape(x.shape[0], -1).to(torch.bfloat16),
        weights.out_proj, weights.out_proj_scale,
    )

    intermediates = None
    if return_intermediates:
        intermediates = GDNBlockIntermediates(
            qkvz=qkvz,
            z=z,
            b=b,
            a=a,
            mixed_qkv=mixed_qkv,
            conv_out=conv_hf,
            g=g,
            beta=beta,
            initial_state=initial_state,
            core_attn_out=core_attn_out,
            gated_norm_out=gated_flat.reshape(x.shape[0], -1).to(torch.bfloat16),
            attention_out=attention_out,
        )
    return GDNBlockOutput(
        attention_out=attention_out,
        intermediates=intermediates,
    )


def _make_smoke_inputs(device: torch.device, seed: int, ba_quantized: bool = False):
    torch.manual_seed(seed)
    tokens, hidden = 12, 32
    k_heads, v_heads, dk, dv = 2, 4, 128, 128
    conv_width, cache_rows, cache_width = 4, 16, 6
    qkv_channels = 2 * k_heads * dk + v_heads * dv
    dtype = torch.bfloat16

    x = torch.randn(tokens, hidden, device=device, dtype=dtype)

    def int8_weights(in_features: int, out_features: int):
        weight = torch.randint(-16, 17, (in_features, out_features), device=device, dtype=torch.int8)
        scale = 0.002 + 0.001 * torch.rand(out_features, device=device, dtype=dtype)
        return weight, scale

    qkvz, qkvz_scale = int8_weights(hidden, qkv_channels + v_heads * dv)
    if ba_quantized:
        ba, ba_scale = int8_weights(hidden, 2 * v_heads)
    else:
        ba = 0.02 * torch.randn(2 * v_heads, hidden, device=device, dtype=dtype)
        ba_scale = None
    out_proj = 0.02 * torch.randn(hidden, v_heads * dv, device=device, dtype=dtype)
    weights = GDNBlockWeights(
        qkvz=qkvz,
        qkvz_scale=qkvz_scale,
        ba=ba,
        ba_scale=ba_scale,
        conv=0.1 * torch.randn(conv_width, qkv_channels, device=device, dtype=dtype),
        a_log=0.1 * torch.randn(v_heads, device=device, dtype=torch.float32),
        dt_bias=0.1 * torch.randn(v_heads, device=device, dtype=torch.float32),
        gated_norm=torch.ones(dv, device=device, dtype=dtype),
        out_proj=out_proj,
        out_proj_scale=None,
    )
    conv_cache = torch.zeros(cache_rows, cache_width, qkv_channels, device=device, dtype=dtype)
    conv_cache[:, : conv_width - 1].normal_()
    ssm_cache = torch.randn(cache_rows, v_heads, dv, dk, device=device, dtype=torch.float32)
    state_indices = torch.tensor([3, 5], device=device, dtype=torch.int32)
    has_initial = torch.tensor([True, False], device=device)
    query_start_loc = torch.tensor([0, 7, tokens], device=device, dtype=torch.int32)
    return (
        x,
        weights,
        conv_cache,
        ssm_cache,
        state_indices,
        has_initial,
        query_start_loc,
        k_heads,
        v_heads,
        dk,
        dv,
    )


def _run_smoke(args: argparse.Namespace) -> None:
    if args.device == "npu":
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            raise RuntimeError("--device npu requested but no Ascend NPU is available")
        device = torch.device("npu:0")
    else:
        device = torch.device("cpu")
    values = _make_smoke_inputs(device, args.seed, args.ba_quantized)
    (
        x,
        weights,
        conv_cache,
        ssm_cache,
        state_indices,
        has_initial,
        query_start_loc,
        k_heads,
        v_heads,
        dk,
        dv,
    ) = values
    old_conv = conv_cache.index_select(0, state_indices).clone()
    old_ssm = ssm_cache.index_select(0, state_indices).clone()
    output = mega_gdn_prefill_golden(
        x,
        weights,
        conv_cache,
        ssm_cache,
        state_indices,
        has_initial,
        query_start_loc,
        num_k_heads=k_heads,
        num_v_heads=v_heads,
        head_k_dim=dk,
        head_v_dim=dv,
        qkvz_layout=args.qkvz_layout,
        gdn_backend=args.gdn_backend,
        return_intermediates=True,
    )
    if output.attention_out.shape != x.shape:
        raise AssertionError("output shape mismatch")
    if torch.equal(old_conv, conv_cache.index_select(0, state_indices)):
        raise AssertionError("conv cache was not updated")
    if torch.equal(old_ssm, ssm_cache.index_select(0, state_indices)):
        raise AssertionError("SSM cache was not updated")
    if output.attention_out.dtype != torch.bfloat16:
        raise AssertionError("attention_out must be BF16")
    if not torch.isfinite(output.attention_out).all():
        raise AssertionError("non-finite output")
    print(
        "smoke ok:",
        f"device={device}",
        f"backend={args.gdn_backend}",
        f"attention_out={tuple(output.attention_out.shape)}",
        f"requests={state_indices.numel()}",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mega_gdn_prefill NPU golden")
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    parser.add_argument("--gdn-backend", choices=("builtin", "recurrent"), default="builtin")
    parser.add_argument("--qkvz-layout", choices=("flat", "interleaved"), default="flat")
    parser.add_argument("--ba-quantized", action="store_true", help="Use dynamic W8A8 for the BA projection")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    _run_smoke(_parse_args())
