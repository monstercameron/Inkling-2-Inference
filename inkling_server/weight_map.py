"""Map official thinkingmachines/Inkling-2-Mini safetensors keys to PyTorch modules."""

GLOBAL_TEXT_NAMES = {
    "model.llm.embed.weight": "model.embed_tokens.weight",
    "model.llm.embed_norm.weight": "model.embed_tokens.embed_norm.weight",
    "model.llm.norm.weight": "model.norm.weight",
    "model.llm.attn_res.output_query": "model.final_input.query",
    "model.llm.unembed.weight": "lm_head.weight",
}

LAYER_TEXT_NAMES = {
    "attn.attn_sink_proj.weight": "self_attn.sink_proj.weight",
    "attn.gate_attn.weight": "self_attn.o_proj.gate_proj.weight",
    "attn.k_sconv.static_w": "self_attn.k_proj.sconv.static_weight",
    "attn.k_sconv.weight": "self_attn.k_proj.sconv.conv1d.weight",
    "attn.k_sconv.weight_proj": "self_attn.k_proj.sconv.weight_proj.weight",
    "attn.q_l2_clip.scale": "self_attn.q_proj.norm.scale",
    "attn.rel_l2_clip.scale": "self_attn.relative_position_bias.norm.scale",
    "attn.rel_logits_proj.proj": "self_attn.relative_position_bias.proj",
    "attn.v_sconv.static_w": "self_attn.v_proj.sconv.static_weight",
    "attn.v_sconv.weight": "self_attn.v_proj.sconv.conv1d.weight",
    "attn.v_sconv.weight_proj": "self_attn.v_proj.sconv.weight_proj.weight",
    "attn.wk_dv.weight": "self_attn.k_proj.linear.weight",
    "attn.wo_ud.weight": "self_attn.o_proj.linear.weight",
    "attn.wq_du.weight": "self_attn.q_proj.linear.weight",
    "attn.wr_du.weight": "self_attn.relative_position_bias.linear.weight",
    "attn.wv_dv.weight": "self_attn.v_proj.linear.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "attn_sconv.weight": "post_attention_convolution.conv1d.weight",
    "k_input_norm.weight": "k_input_layernorm.weight",
    "mlp.gate.bias": "mlp.gate.e_score_correction_bias",
    "mlp.gate.weight": "mlp.gate.weight",
    "mlp_norm.weight": "post_attention_layernorm.weight",
    "mlp_sconv.weight": "post_mlp_convolution.conv1d.weight",
    "q_input_norm.weight": "q_input_layernorm.weight",
    "v_input_norm.weight": "v_input_layernorm.weight",
}

for _src, _dst in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
    for _sproj, _dproj in (("down_weight", "down_proj.weight"),
                           ("forget_weight", "forget_gate_proj.weight"),
                           ("gain_weight", "message_gate_proj.weight")):
        LAYER_TEXT_NAMES[f"controllers.{_src}.{_sproj}"] = f"{_dst}_message_gate.{_dproj}"

GLOBAL_VISION_NAMES = {
    "model.visual.backbone.embeddings.class_embedding": "embeddings.class_embedding",
    "model.visual.backbone.embeddings.cls_position_embedding": "embeddings.cls_position_embedding",
    "model.visual.backbone.embeddings.patch_embedding.weight": "embeddings.patch_embedding.weight",
    "model.visual.backbone.embeddings.position_embedding": "embeddings.position_embedding.weight",
    "model.visual.backbone.ln_pre.weight": "pre_layernorm.weight",
    "model.visual.backbone.ln_pre.bias": "pre_layernorm.bias",
    "model.visual.proj_in.weight": "merger.linear_1.weight",
    "model.visual.proj_out.weight": "merger.linear_2.weight",
}

VISION_LAYER_NAMES = {
    "ln_1.weight": "layernorm_before.weight",
    "ln_1.bias": "layernorm_before.bias",
    "ln_2.weight": "layernorm_after.weight",
    "ln_2.bias": "layernorm_after.bias",
    "ls_1.gamma": "lambda_1",
    "ls_2.gamma": "lambda_2",
    "mlp.c_fc.weight": "mlp.fc1.weight",
    "mlp.c_fc.bias": "mlp.fc1.bias",
    "mlp.c_proj.weight": "mlp.fc2.weight",
    "mlp.c_proj.bias": "mlp.fc2.bias",
    "self_attn.q_proj.weight": "self_attn.q_proj.weight",
    "self_attn.q_proj.bias": "self_attn.q_proj.bias",
    "self_attn.k_proj.weight": "self_attn.k_proj.weight",
    "self_attn.k_proj.bias": "self_attn.k_proj.bias",
    "self_attn.v_proj.weight": "self_attn.v_proj.weight",
    "self_attn.v_proj.bias": "self_attn.v_proj.bias",
    "self_attn.out_proj.weight": "self_attn.out_proj.weight",
    "self_attn.out_proj.bias": "self_attn.out_proj.bias",
}

EXPERT_SUFFIXES = (
    "mlp.experts.w13_weight",
    "mlp.experts.w13_weight_scale",
    "mlp.experts.w13_weight_amax",
    "mlp.experts.w13_weight_outer_scale_denominator",
    "mlp.experts.w2_weight",
    "mlp.experts.w2_weight_scale",
    "mlp.experts.w2_weight_amax",
    "mlp.experts.w2_weight_outer_scale_denominator",
)


def map_safetensors_key(name: str) -> tuple[str, str] | None:
    """Return (group, target_name) for a checkpoint key, or None if unrecognized."""
    if name in GLOBAL_TEXT_NAMES:
        return ("text", GLOBAL_TEXT_NAMES[name])
    if name in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"):
        return ("message_query", name)
    if name.startswith("model.llm.attn_res.attn_queries."):
        suffix = name.removeprefix("model.llm.attn_res.attn_queries.")
        if not suffix.isdigit():
            return None
        return ("text", f"model.layers.{int(suffix) + 1}.attention_input.query")
    if name.startswith("model.llm.attn_res.mlp_queries."):
        suffix = name.removeprefix("model.llm.attn_res.mlp_queries.")
        if not suffix.isdigit():
            return None
        return ("text", f"model.layers.{int(suffix)}.mlp_input.query")
    if name.startswith("model.llm.layers."):
        parts = name.split(".", 4)
        if len(parts) < 5:
            return None
        layer, suffix = parts[3], parts[4]
        if suffix in EXPERT_SUFFIXES:
            return ("expert", f"{layer}.{suffix.removeprefix('mlp.experts.')}")
        mapped = LAYER_TEXT_NAMES.get(suffix)
        if mapped is not None:
            return ("text", f"model.layers.{layer}.{mapped}")
        return None
    if name in GLOBAL_VISION_NAMES:
        return ("vision", GLOBAL_VISION_NAMES[name])
    if name.startswith("model.visual.backbone.layers."):
        parts = name.split(".", 5)
        if len(parts) < 6:
            return None
        layer, suffix = parts[4], parts[5]
        mapped = VISION_LAYER_NAMES.get(suffix)
        if mapped is not None:
            return ("vision", f"layers.{layer}.{mapped}")
        return None
    return None
