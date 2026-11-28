"""Fused Inkling 2 decoder layers, preallocated block-residual stack, and router top-k kernel."""

import copy
import os
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopFullDecoderLayer,
    Inkling2LoopFullLoopDecoderLayer,
    Inkling2LoopSlidingDecoderLayer,
    Inkling2LoopSlidingLoopDecoderLayer,
    Inkling2LoopTextModel,
    Inkling2LoopTopKRouter,
    get_relative_distance,
)

from .norms import rms_norm

# Opt-in late-layer expert tail-skipping presets inspired by Strata (OFF by default for exact lossless output).
# - "turbo": visits 30..41 (Core Pass 2), drop ranks 7..8 when share <= 0.08, no renorm (~99.1% exact token match).
# - "turbo-max": visits 0..47 (all visits), drop ranks 6..8 when share <= 0.08, renorm kept weights (~16% fewer reads).
_TAIL_SKIP_PRESETS = {
    "off": None,
    "0": None,
    "": None,
    "turbo": {"first_rank": 6, "thr": 0.08, "renorm": False, "visits": frozenset(range(30, 42))},
    "turbo-max": {"first_rank": 5, "thr": 0.08, "renorm": True, "visits": frozenset(range(0, 48))},
    "turbo_max": {"first_rank": 5, "thr": 0.08, "renorm": True, "visits": frozenset(range(0, 48))},
}


def get_tail_skip_config(mode: str | None = None) -> dict | None:
    """Resolve opt-in tail-skip preset from explicit mode or INKLING_TURBO env var (off by default)."""
    raw = (os.environ.get("INKLING_TURBO", "off") if mode is None else mode).strip().lower()
    return _TAIL_SKIP_PRESETS.get(raw)


@triton.jit
def _add_cast_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK: tl.constexpr):
    """Fused (a.float() + b.float()).to(out_dtype) avoiding intermediate FP32 copies."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, a + b, mask=mask)


def fused_add(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    a = a.contiguous()
    b = b.contiguous()
    out = torch.empty(a.shape, device=a.device, dtype=out_dtype)
    n = a.numel()
    _add_cast_kernel[(triton.cdiv(n, 1024),)](a, b, out, n, BLOCK=1024, num_warps=4)
    return out


@triton.jit
def _router_sigmoid_topk8_kernel(
    logits_ptr, bias_ptr, weights_ptr, indices_ptr,
    route_scale,
    tail_thr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    TAIL_FIRST_RANK: tl.constexpr,
    TAIL_RENORM: tl.constexpr,
):
    """Fused sigmoid + bias + top-8 selection + L1 normalize * route_scale (with optional opt-in tail-skip)."""
    tok = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, E_PAD)
    valid = e < E
    raw = tl.load(logits_ptr + tok * E + e, mask=valid, other=-float("inf")).to(tl.float32)
    scores = tl.sigmoid(raw)
    bias = tl.load(bias_ptr + e, mask=valid, other=0.0).to(tl.float32)
    key = tl.where(valid, scores + bias, -float("inf"))

    # Iterative argmax for top-8 over 128 elements (8 register reductions, zero global memory traffic).
    i0 = tl.argmax(key, axis=0)
    w0 = tl.sum(tl.where(e == i0, scores, 0.0), axis=0)
    key = tl.where(e == i0, -float("inf"), key)

    i1 = tl.argmax(key, axis=0)
    w1 = tl.sum(tl.where(e == i1, scores, 0.0), axis=0)
    key = tl.where(e == i1, -float("inf"), key)

    i2 = tl.argmax(key, axis=0)
    w2 = tl.sum(tl.where(e == i2, scores, 0.0), axis=0)
    key = tl.where(e == i2, -float("inf"), key)

    i3 = tl.argmax(key, axis=0)
    w3 = tl.sum(tl.where(e == i3, scores, 0.0), axis=0)
    key = tl.where(e == i3, -float("inf"), key)

    i4 = tl.argmax(key, axis=0)
    w4 = tl.sum(tl.where(e == i4, scores, 0.0), axis=0)
    key = tl.where(e == i4, -float("inf"), key)

    i5 = tl.argmax(key, axis=0)
    w5 = tl.sum(tl.where(e == i5, scores, 0.0), axis=0)
    key = tl.where(e == i5, -float("inf"), key)

    i6 = tl.argmax(key, axis=0)
    w6 = tl.sum(tl.where(e == i6, scores, 0.0), axis=0)
    key = tl.where(e == i6, -float("inf"), key)

    i7 = tl.argmax(key, axis=0)
    w7 = tl.sum(tl.where(e == i7, scores, 0.0), axis=0)

    w_sum = w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + 1.0e-20
    if TAIL_FIRST_RANK < 8:
        inv_share = 1.0 / w_sum
        if TAIL_FIRST_RANK <= 5:
            drop5 = (w5 * inv_share) <= tail_thr
            i5 = tl.where(drop5, -1, i5)
            w5 = tl.where(drop5, 0.0, w5)
        if TAIL_FIRST_RANK <= 6:
            drop6 = (w6 * inv_share) <= tail_thr
            i6 = tl.where(drop6, -1, i6)
            w6 = tl.where(drop6, 0.0, w6)
        drop7 = (w7 * inv_share) <= tail_thr
        i7 = tl.where(drop7, -1, i7)
        w7 = tl.where(drop7, 0.0, w7)
        if TAIL_RENORM:
            w_sum = w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + 1.0e-20

    inv = route_scale / w_sum

    base = tok * 8
    tl.store(indices_ptr + base + 0, i0.to(tl.int64))
    tl.store(indices_ptr + base + 1, i1.to(tl.int64))
    tl.store(indices_ptr + base + 2, i2.to(tl.int64))
    tl.store(indices_ptr + base + 3, i3.to(tl.int64))
    tl.store(indices_ptr + base + 4, i4.to(tl.int64))
    tl.store(indices_ptr + base + 5, i5.to(tl.int64))
    tl.store(indices_ptr + base + 6, i6.to(tl.int64))
    tl.store(indices_ptr + base + 7, i7.to(tl.int64))

    tl.store(weights_ptr + base + 0, w0 * inv)
    tl.store(weights_ptr + base + 1, w1 * inv)
    tl.store(weights_ptr + base + 2, w2 * inv)
    tl.store(weights_ptr + base + 3, w3 * inv)
    tl.store(weights_ptr + base + 4, w4 * inv)
    tl.store(weights_ptr + base + 5, w5 * inv)
    tl.store(weights_ptr + base + 6, w6 * inv)
    tl.store(weights_ptr + base + 7, w7 * inv)


def _install_fused_router(model, tail_skip_mode: str | None = None):
    tail_cfg = get_tail_skip_config(tail_skip_mode)
    text = getattr(model, "model", None)
    if text is not None:
        text._active_visit = -1
        text._tail_skip_cfg = tail_cfg

    for module in model.modules():
        if not isinstance(module, Inkling2LoopTopKRouter):
            continue
        if module.top_k != 8 or module.score_fn is not F.sigmoid and getattr(module.score_fn, "__name__", "") != "sigmoid":
            # Check by running on a scalar or class name
            if module.top_k != 8 or not isinstance(module.score_fn, torch.nn.Sigmoid):
                continue

        def router_forward(self, hidden_states: torch.Tensor, _text=text):
            flat = hidden_states.reshape(-1, self.hidden_dim)
            if flat.dtype != torch.float32:
                flat = flat.float()
            logits = F.linear(flat, self.weight)
            n = logits.shape[0]
            weights = torch.empty((n, 8), device=logits.device, dtype=torch.float32)
            indices = torch.empty((n, 8), device=logits.device, dtype=torch.long)
            cfg = getattr(_text, "_tail_skip_cfg", None) if _text is not None else None
            visit = getattr(_text, "_active_visit", -1) if _text is not None else -1
            if cfg is not None and visit in cfg["visits"]:
                first_rank = cfg["first_rank"]
                tail_thr = float(cfg["thr"])
                tail_renorm = bool(cfg["renorm"])
            else:
                first_rank = 8
                tail_thr = 0.0
                tail_renorm = False
            _router_sigmoid_topk8_kernel[(n,)](
                logits, self.e_score_correction_bias, weights, indices,
                float(self.routed_scaling_factor),
                tail_thr,
                E=self.num_experts, E_PAD=triton.next_power_of_2(self.num_experts),
                TAIL_FIRST_RANK=first_rank,
                TAIL_RENORM=tail_renorm,
                num_warps=4,
            )
            return logits, weights, indices

        module.forward = types.MethodType(router_forward, module)


def _norm_to(norm_mod, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return rms_norm(x, norm_mod.weight, norm_mod.variance_epsilon, out_dtype=out_dtype)


def _install_fused_decoder_layers(model):
    """Eliminate redundant FP32 copies and .to(dtype) casts inside decoder layers + support preallocated block stack."""
    for layer in model.model.layers:
        if isinstance(layer, Inkling2LoopSlidingDecoderLayer):
            def fwd_sliding(
                self, hidden_states, block_states,
                attention_mask=None, relative_distance=None, conv_mask=None, cache=None,
                block_buf=None, block_count=None, **kwargs,
            ):
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if self.attention_input is not None:
                    hidden_states = self.attention_input(block_states, hidden_states)[0]
                hidden_states, _ = self.self_attn(
                    hidden_states=_norm_to(self.input_layernorm, hidden_states, dtype),
                    attention_mask=attention_mask, relative_distance=relative_distance,
                    conv_mask=conv_mask, cache=cache, **kwargs,
                )
                hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
                if self.is_block_boundary:
                    residual = hidden_states = hidden_states.float()
                    if block_buf is not None:
                        block_buf[:, :, block_count, :].copy_(block_residual)
                        block_states = block_buf[:, :, :block_count + 1, :]
                    else:
                        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                else:
                    residual = hidden_states = fused_add(block_residual, hidden_states, torch.float32)

                hidden_states = self.mlp_input(block_states, hidden_states)[0]
                hidden_states = self.mlp(_norm_to(self.post_attention_layernorm, hidden_states, dtype))
                hidden_states = self.post_mlp_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
                return fused_add(residual, hidden_states, dtype)

            layer.forward = types.MethodType(fwd_sliding, layer)
            layer._fused_loop = True

        elif isinstance(layer, Inkling2LoopSlidingLoopDecoderLayer):
            def fwd_sliding_loop(
                self, hidden_states, block_states, messages=None,
                attention_mask=None, relative_distance=None, conv_mask=None, cache=None, cache_offset=0,
                block_buf=None, block_count=None, precomputed_attn_in=None, **kwargs,
            ):
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if precomputed_attn_in is not None:
                    hidden_states = precomputed_attn_in
                else:
                    hidden_states = self.attention_input(block_states, hidden_states)[0]

                if messages is None:
                    q_h = k_h = v_h = _norm_to(self.input_layernorm, hidden_states, dtype)
                else:
                    qm, km, vm, mlp_message = messages.unbind(-2)
                    q_h = _norm_to(self.input_layernorm, self.q_message_gate(hidden_states, qm), dtype)
                    k_h = _norm_to(self.input_layernorm, self.k_message_gate(hidden_states, km), dtype)
                    v_h = _norm_to(self.input_layernorm, self.v_message_gate(hidden_states, vm), dtype)

                hidden_states, _ = self.self_attn(
                    hidden_states=q_h, key_hidden_states=k_h, value_hidden_states=v_h,
                    attention_mask=attention_mask, relative_distance=relative_distance,
                    conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
                )
                hidden_states = self.post_attention_convolution(
                    hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
                )
                if self.is_block_boundary:
                    residual = hidden_states = hidden_states.float()
                    if block_buf is not None:
                        block_buf[:, :, block_count, :].copy_(block_residual)
                        block_states = block_buf[:, :, :block_count + 1, :]
                    else:
                        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                else:
                    residual = hidden_states = fused_add(block_residual, hidden_states, torch.float32)

                hidden_states = self.mlp_input(block_states, hidden_states)[0]
                if messages is not None:
                    hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
                hidden_states = self.mlp(_norm_to(self.post_attention_layernorm, hidden_states, dtype))
                hidden_states = self.post_mlp_convolution(
                    hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
                )
                return fused_add(residual, hidden_states, dtype)

            layer.forward = types.MethodType(fwd_sliding_loop, layer)
            layer._fused_loop = True

        elif isinstance(layer, Inkling2LoopFullDecoderLayer):
            def fwd_full(
                self, hidden_states, block_states,
                attention_mask=None, relative_distance=None, conv_mask=None, cache=None,
                block_buf=None, block_count=None, **kwargs,
            ):
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if self.attention_input is None:
                    q_in = k_in = v_in = hidden_states
                else:
                    q_in, k_in, v_in = self.attention_input(block_states, hidden_states)

                hidden_states, _ = self.self_attn(
                    hidden_states=_norm_to(self.q_input_layernorm, q_in, dtype),
                    key_hidden_states=_norm_to(self.k_input_layernorm, k_in, dtype),
                    value_hidden_states=_norm_to(self.v_input_layernorm, v_in, dtype),
                    attention_mask=attention_mask, relative_distance=relative_distance,
                    conv_mask=conv_mask, cache=cache, **kwargs,
                )
                hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
                if self.is_block_boundary:
                    residual = hidden_states = hidden_states.float()
                    if block_buf is not None:
                        block_buf[:, :, block_count, :].copy_(block_residual)
                        block_states = block_buf[:, :, :block_count + 1, :]
                    else:
                        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                else:
                    residual = hidden_states = fused_add(block_residual, hidden_states, torch.float32)

                hidden_states = self.mlp_input(block_states, hidden_states)[0]
                hidden_states = self.mlp(_norm_to(self.post_attention_layernorm, hidden_states, dtype))
                hidden_states = self.post_mlp_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
                return fused_add(residual, hidden_states, dtype)

            layer.forward = types.MethodType(fwd_full, layer)
            layer._fused_loop = True

        elif isinstance(layer, Inkling2LoopFullLoopDecoderLayer):
            def fwd_full_loop(
                self, hidden_states, block_states, messages=None,
                attention_mask=None, relative_distance=None, conv_mask=None, cache=None, cache_offset=0,
                block_buf=None, block_count=None, precomputed_attn_in=None, **kwargs,
            ):
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if precomputed_attn_in is not None:
                    q_in, k_in, v_in = precomputed_attn_in
                else:
                    q_in, k_in, v_in = self.attention_input(block_states, hidden_states)

                if messages is not None:
                    qm, km, vm, mlp_message = messages.unbind(-2)
                    q_in = self.q_message_gate(q_in, qm)
                    k_in = self.k_message_gate(k_in, km)
                    v_in = self.v_message_gate(v_in, vm)

                hidden_states, _ = self.self_attn(
                    hidden_states=_norm_to(self.q_input_layernorm, q_in, dtype),
                    key_hidden_states=_norm_to(self.k_input_layernorm, k_in, dtype),
                    value_hidden_states=_norm_to(self.v_input_layernorm, v_in, dtype),
                    attention_mask=attention_mask, relative_distance=relative_distance,
                    conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
                )
                hidden_states = self.post_attention_convolution(
                    hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
                )
                if self.is_block_boundary:
                    residual = hidden_states = hidden_states.float()
                    if block_buf is not None:
                        block_buf[:, :, block_count, :].copy_(block_residual)
                        block_states = block_buf[:, :, :block_count + 1, :]
                    else:
                        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                else:
                    residual = hidden_states = fused_add(block_residual, hidden_states, torch.float32)

                hidden_states = self.mlp_input(block_states, hidden_states)[0]
                if messages is not None:
                    hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
                hidden_states = self.mlp(_norm_to(self.post_attention_layernorm, hidden_states, dtype))
                hidden_states = self.post_mlp_convolution(
                    hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
                )
                return fused_add(residual, hidden_states, dtype)

            layer.forward = types.MethodType(fwd_full_loop, layer)
            layer._fused_loop = True


def _install_fast_text_forward(model):
    """Replace Inkling2LoopTextModel.forward for fast B=1 unmasked inference:
    - Skips unused causal mask and relative_distance allocations on prefill (saves ~670 MB per 4K chunk!)
    - Preallocates the block-residual stack (zero torch.cat copies!)
    - Reuses layer loop_start's prelude attention_input across all 3 loop passes
    """
    text = model.model
    if not isinstance(text, Inkling2LoopTextModel):
        return
    original_forward = text.forward

    def fast_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=False,
        output_hidden_states=False,
        output_router_logits=False,
        original=original_forward,
        **kwargs,
    ):
        # Fall back to reference for batched/masked/output-recording calls.
        if (
            output_attentions
            or output_hidden_states
            or output_router_logits
            or (attention_mask is not None and not isinstance(attention_mask, dict))
        ):
            return original(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache,
                output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                output_router_logits=output_router_logits, **kwargs,
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.shape[0] != 1:
            return original(
                input_ids=None, attention_mask=attention_mask, position_ids=position_ids,
                cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs,
            )

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        q_len = inputs_embeds.shape[1]
        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(q_len, device=inputs_embeds.device) + past_seen_tokens).unsqueeze(0)

        # Fused prefill attention computes distances on-the-fly; only single-token dynamic decode needs relative_distance.
        if q_len == 1:
            rel_full = get_relative_distance(inputs_embeds, cache, is_sliding=False)
            rel_sliding = get_relative_distance(inputs_embeds, cache, is_sliding=True)
        else:
            rel_full = rel_sliding = None

        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        num_loop_layers = loop_end - loop_start

        if cache is not None and len(cache.layers) == self.config.num_hidden_layers:
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (self.config.loop_num_passes - 1)]

        # Preallocate block stack buffer (max blocks = number of block boundaries in one pass = 4 for Mini).
        max_blocks = sum(1 for layer in self.layers if layer.is_block_boundary) + 1
        hidden_states = inputs_embeds
        dtype = hidden_states.dtype
        block_buf = torch.empty((1, q_len, max_blocks, hidden_states.shape[-1]), dtype=dtype, device=hidden_states.device)
        n_blocks = 0

        # Optional DFlash 2 target hidden-state capture (e.g. visits [5, 23, 41, 48]) without slow output_hidden_states.
        dflash_taps = kwargs.pop("_dflash_taps", None)
        dflash_tap_visits = kwargs.pop("_dflash_tap_visits", (5, 23, 41, 48))
        dflash_tap_tail = kwargs.pop("_dflash_tap_tail", None)
        tap_map = {v: i for i, v in enumerate(dflash_tap_visits[:-1])} if dflash_taps is not None else None
        visit = 0

        def _record_tap(v: int, hs: torch.Tensor):
            if tap_map is None:
                return
            slot = tap_map.get(v)
            if slot is not None:
                dflash_taps[slot] = (hs[:, -dflash_tap_tail:, :] if dflash_tap_tail else hs).detach()

        # Pre-loop layers
        for decoder_layer in self.layers[:loop_start]:
            _record_tap(visit, hidden_states)
            self._active_visit = visit
            rel = rel_sliding if decoder_layer.attention_type == "sliding_attention" else rel_full
            new_hidden_states = decoder_layer(
                hidden_states, block_buf[:, :, :n_blocks, :],
                attention_mask=None, relative_distance=rel, conv_mask=None,
                cache=cache, position_ids=position_ids,
                block_buf=block_buf, block_count=n_blocks, **kwargs,
            )
            if decoder_layer.is_block_boundary:
                # decoder_layer already wrote block_residual into block_buf[:, :, n_blocks, :]
                n_blocks += 1
            hidden_states = new_hidden_states
            visit += 1

        pre_loop_hidden_states = hidden_states
        num_pre_loop_blocks = n_blocks

        # Compute layer[loop_start]'s attention_input once and reuse across all loop passes!
        first_loop_layer = self.layers[loop_start]
        prelude_attn_in = first_loop_layer.attention_input(block_buf[:, :, :num_pre_loop_blocks, :], pre_loop_hidden_states)
        if isinstance(first_loop_layer, Inkling2LoopSlidingLoopDecoderLayer):
            prelude_attn_in = prelude_attn_in[0]

        # First pass over loop layers
        for idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
            _record_tap(visit, hidden_states)
            self._active_visit = visit
            rel = rel_sliding if decoder_layer.attention_type == "sliding_attention" else rel_full
            new_hidden_states = decoder_layer(
                hidden_states, block_buf[:, :, :n_blocks, :],
                attention_mask=None, relative_distance=rel, conv_mask=None,
                cache=cache, position_ids=position_ids,
                block_buf=block_buf, block_count=n_blocks,
                precomputed_attn_in=prelude_attn_in if idx == 0 else None, **kwargs,
            )
            if decoder_layer.is_block_boundary:
                n_blocks += 1
            hidden_states = new_hidden_states
            visit += 1

        # Remaining passes restart from pre-loop state and read messages from previous pass's blocks.
        prev_block_buf = None
        for loop_idx in range(1, self.config.loop_num_passes):
            prev_slice = block_buf[:, :, num_pre_loop_blocks + 1 : n_blocks, :]
            if prev_block_buf is None:
                prev_block_buf = prev_slice.clone()
            else:
                prev_block_buf.copy_(prev_slice)
            previous_hidden_states = hidden_states
            hidden_states = pre_loop_hidden_states
            n_blocks = num_pre_loop_blocks

            cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
            for loop_layer_idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
                _record_tap(visit, hidden_states)
                self._active_visit = visit
                messages = self.message_input(prev_block_buf, previous_hidden_states, loop_layer_idx)
                rel = rel_sliding if decoder_layer.attention_type == "sliding_attention" else rel_full
                new_hidden_states = decoder_layer(
                    hidden_states, block_buf[:, :, :n_blocks, :], messages,
                    attention_mask=None, relative_distance=rel, conv_mask=None,
                    cache=cache, cache_offset=cache_offset, position_ids=position_ids,
                    block_buf=block_buf, block_count=n_blocks,
                    precomputed_attn_in=prelude_attn_in if loop_layer_idx == 0 else None, **kwargs,
                )
                if decoder_layer.is_block_boundary:
                    n_blocks += 1
                hidden_states = new_hidden_states
                visit += 1

        # Post-loop layers
        for decoder_layer in self.layers[loop_end:]:
            _record_tap(visit, hidden_states)
            self._active_visit = visit
            rel = rel_sliding if decoder_layer.attention_type == "sliding_attention" else rel_full
            new_hidden_states = decoder_layer(
                hidden_states, block_buf[:, :, :n_blocks, :],
                attention_mask=None, relative_distance=rel, conv_mask=None,
                cache=cache, position_ids=position_ids,
                block_buf=block_buf, block_count=n_blocks, **kwargs,
            )
            if decoder_layer.is_block_boundary:
                n_blocks += 1
            hidden_states = new_hidden_states
            visit += 1

        self._active_visit = -1
        hidden_states = self.final_input(block_buf[:, :, :n_blocks, :], hidden_states)[0]
        hidden_states = _norm_to(self.norm, hidden_states, dtype)
        if dflash_taps is not None:
            dflash_taps[-1] = (hidden_states[:, -dflash_tap_tail:, :] if dflash_tap_tail else hidden_states).detach()
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    text.forward = types.MethodType(fast_forward, text)


def install_fused_loop(model, tail_skip_mode: str | None = None):
    """Install fused router top-k, fused decoder layers, and zero-copy preallocated block-stack forward."""
    _install_fused_router(model, tail_skip_mode=tail_skip_mode)
    _install_fused_decoder_layers(model)
    _install_fast_text_forward(model)
