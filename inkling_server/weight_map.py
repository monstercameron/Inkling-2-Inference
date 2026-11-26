"""Map Inkling 2 Mini GGUF tensor names to the PyTorch model structure."""

GLOBAL_NAMES = {
    "token_embd.weight": "model.embed_tokens.weight",
    "token_embd_norm.weight": "model.embed_tokens.embed_norm.weight",
    "output_norm.weight": "model.norm.weight",
    "output_res_query.weight": "model.final_input.query",
    "output.weight": "lm_head.weight",
}

LAYER_NAMES = {
    "attn_gate.weight": "self_attn.o_proj.gate_proj.weight",
    "attn_k.weight": "self_attn.k_proj.linear.weight",
    "attn_k_conv.weight": "self_attn.k_proj.sconv.conv1d.weight",
    "attn_k_conv_proj.weight": "self_attn.k_proj.sconv.weight_proj.weight",
    "attn_k_inp_norm.weight": "k_input_layernorm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "attn_output.weight": "self_attn.o_proj.linear.weight",
    "attn_post_conv.weight": "post_attention_convolution.conv1d.weight",
    "attn_q.weight": "self_attn.q_proj.linear.weight",
    "attn_q_clip.weight": "self_attn.q_proj.norm.scale",
    "attn_q_inp_norm.weight": "q_input_layernorm.weight",
    "attn_rel.weight": "self_attn.relative_position_bias.linear.weight",
    "attn_rel_bias.weight": "self_attn.relative_position_bias.proj",
    "attn_rel_clip.weight": "self_attn.relative_position_bias.norm.scale",
    "attn_res_query.weight": "attention_input.query",
    "attn_sink_proj.weight": "self_attn.sink_proj.weight",
    "attn_v.weight": "self_attn.v_proj.linear.weight",
    "attn_v_conv.weight": "self_attn.v_proj.sconv.conv1d.weight",
    "attn_v_conv_proj.weight": "self_attn.v_proj.sconv.weight_proj.weight",
    "attn_v_inp_norm.weight": "v_input_layernorm.weight",
    "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
    "ffn_down_exps.weight": "mlp.experts.down_proj",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_up_exps.weight": "mlp.experts.gate_up_proj",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_post_conv.weight": "post_mlp_convolution.conv1d.weight",
    "ffn_res_query.weight": "mlp_input.query",
}

for short_name, module in (("q", "q"), ("k", "k"), ("v", "v"), ("ffn", "mlp")):
    for short_projection, projection in (("down", "down_proj"), ("forget", "forget_gate_proj"), ("gain", "message_gate_proj")):
        LAYER_NAMES[f"loop_{short_name}_ctrl_{short_projection}.weight"] = f"{module}_message_gate.{projection}.weight"


def map_name(name: str) -> str | None:
    if name in GLOBAL_NAMES:
        return GLOBAL_NAMES[name]
    if not name.startswith("blk."):
        return None
    _, layer, suffix = name.split(".", 2)
    if suffix == "loop_msg_query.weight":
        return "model.message_input.query"
    target = LAYER_NAMES.get(suffix)
    if target is None:
        return None
    if int(layer) % 6 == 5 and suffix in ("attn_k_conv.weight", "attn_v_conv.weight"):
        target = target.replace("conv1d.weight", "static_weight")
    return f"model.layers.{layer}.{target}"
