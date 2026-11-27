"""Static KV/conv cache and CUDA Graph decode runner for Inkling 2 Mini."""

import torch
import triton
import triton.language as tl


@triton.jit
def _kv_scatter_kernel(
    k_src_ptr, v_src_ptr, k_dst_ptr, v_dst_ptr, pos_ptr,
    k_stride_h, k_stride_s,
    v_stride_h, v_stride_s,
    HEAD_DIM: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
):
    head = tl.program_id(0)
    d = tl.arange(0, HEAD_DIM)
    pos = tl.load(pos_ptr).to(tl.int64)
    slot = (pos & (SLIDING_WINDOW - 1)) if SLIDING_WINDOW > 0 else pos
    k_val = tl.load(k_src_ptr + head * HEAD_DIM + d)
    v_val = tl.load(v_src_ptr + head * HEAD_DIM + d)
    tl.store(k_dst_ptr + head * k_stride_h + slot * k_stride_s + d, k_val)
    tl.store(v_dst_ptr + head * v_stride_h + slot * v_stride_s + d, v_val)


@triton.jit
def _conv_shift_kernel(state_ptr, new_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    a = tl.load(state_ptr + idx * 4 + 1, valid, 0.0)
    b = tl.load(state_ptr + idx * 4 + 2, valid, 0.0)
    c = tl.load(state_ptr + idx * 4 + 3, valid, 0.0)
    d = tl.load(new_ptr + idx, valid, 0.0).to(tl.float32)
    tl.store(state_ptr + idx * 4, a, valid)
    tl.store(state_ptr + idx * 4 + 1, b, valid)
    tl.store(state_ptr + idx * 4 + 2, c, valid)
    tl.store(state_ptr + idx * 4 + 3, d, valid)


class StaticDecodeCache:
    """Fixed-address ring/append KV + in-place conv cache compatible with CUDA Graph capture."""

    def __init__(self, config, full_capacity: int, device="cuda", dtype=torch.bfloat16):
        self.config = config
        self.full_capacity = int(full_capacity)
        self.sliding_window = int(config.sliding_window_size)
        self.device = torch.device(device)
        self.dtype = dtype

        n_phys = config.num_hidden_layers
        loop_start = config.loop_layer_index_start
        loop_end = config.loop_layer_index_end
        n_loop = loop_end - loop_start
        self.num_slots = n_phys + (config.loop_num_passes - 1) * n_loop

        self.pos_gpu = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._split_scratch_bufs: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.is_sliding = []
        self.k_cache = []
        self.v_cache = []
        self.conv_states: list[dict[int, torch.Tensor]] = []

        for slot in range(self.num_slots):
            phys = slot if slot < n_phys else loop_start + (slot - n_phys) % n_loop
            sliding = config.layer_types[phys] == "hybrid_sliding"
            self.is_sliding.append(sliding)
            kv_heads = config.swa_num_key_value_heads if sliding else config.num_key_value_heads
            head_dim = config.swa_head_dim if sliding else config.head_dim
            kv_cap = self.sliding_window if sliding else self.full_capacity
            self.k_cache.append(torch.empty((1, kv_heads, kv_cap, head_dim), dtype=dtype, device=self.device))
            self.v_cache.append(torch.empty((1, kv_heads, kv_cap, head_dim), dtype=dtype, device=self.device))
            kv_hidden = kv_heads * head_dim
            # conv_idx 0, 1: k/v sconv; conv_idx 2, 3: post_attn / post_mlp sconv
            self.conv_states.append({
                0: torch.zeros((1, kv_hidden, config.sconv_kernel_size), dtype=torch.float32, device=self.device),
                1: torch.zeros((1, kv_hidden, config.sconv_kernel_size), dtype=torch.float32, device=self.device),
                2: torch.zeros((1, config.hidden_size, config.sconv_kernel_size), dtype=torch.float32, device=self.device),
                3: torch.zeros((1, config.hidden_size, config.sconv_kernel_size), dtype=torch.float32, device=self.device),
            })

    def load_from_dynamic(self, dynamic_cache, prompt_len: int):
        """Copy prefill KV and conv states from HuggingFace DynamicCache into static buffers (batched copies)."""
        kv_dsts: list[torch.Tensor] = []
        kv_srcs: list[torch.Tensor] = []
        conv_dsts: list[torch.Tensor] = []
        conv_srcs: list[torch.Tensor] = []
        conv_zeros: list[torch.Tensor] = []

        for slot in range(self.num_slots):
            layer = dynamic_cache.layers[slot]
            k_src, v_src = layer.keys, layer.values
            k_dst, v_dst = self.k_cache[slot], self.v_cache[slot]
            length = k_src.shape[2]
            if self.is_sliding[slot]:
                # DynamicSlidingWindowLayer holds the last L = min(prompt_len, sliding_window - 1) tokens
                # covering positions [prompt_len - L .. prompt_len - 1].
                start_pos = prompt_len - length
                first_ring = start_pos & (self.sliding_window - 1)
                first_chunk = min(length, self.sliding_window - first_ring)
                kv_dsts.append(k_dst[:, :, first_ring:first_ring + first_chunk, :])
                kv_srcs.append(k_src[:, :, :first_chunk, :])
                kv_dsts.append(v_dst[:, :, first_ring:first_ring + first_chunk, :])
                kv_srcs.append(v_src[:, :, :first_chunk, :])
                rem = length - first_chunk
                if rem > 0:
                    kv_dsts.append(k_dst[:, :, :rem, :])
                    kv_srcs.append(k_src[:, :, first_chunk:, :])
                    kv_dsts.append(v_dst[:, :, :rem, :])
                    kv_srcs.append(v_src[:, :, first_chunk:, :])
            else:
                kv_dsts.append(k_dst[:, :, :length, :])
                kv_srcs.append(k_src)
                kv_dsts.append(v_dst[:, :, :length, :])
                kv_srcs.append(v_src)

            src_convs = getattr(layer, "conv_states", None) or {}
            for cidx, dst_conv in self.conv_states[slot].items():
                src_c = src_convs.get(cidx)
                if src_c is not None:
                    conv_dsts.append(dst_conv)
                    conv_srcs.append(src_c)
                else:
                    conv_zeros.append(dst_conv)

        if kv_dsts:
            # Split contiguous slices (e.g. full-attn or non-wrapped SWA) from strided slices?
            # Both use batched _foreach_copy_ to avoid ~288 individual kernel launches.
            torch._foreach_copy_(kv_dsts, kv_srcs)
        if conv_dsts:
            torch._foreach_copy_(conv_dsts, conv_srcs)
        if conv_zeros:
            torch._foreach_zero_(conv_zeros)

    def copy_from_static(self, other: "StaticDecodeCache", current_len: int):
        """Preserve active KV and conv state when growing full-attention capacity."""
        for slot in range(self.num_slots):
            if self.is_sliding[slot]:
                self.k_cache[slot].copy_(other.k_cache[slot])
                self.v_cache[slot].copy_(other.v_cache[slot])
            else:
                self.k_cache[slot][:, :, :current_len, :].copy_(other.k_cache[slot][:, :, :current_len, :])
                self.v_cache[slot][:, :, :current_len, :].copy_(other.v_cache[slot][:, :, :current_len, :])
            for cidx, dst_conv in self.conv_states[slot].items():
                dst_conv.copy_(other.conv_states[slot][cidx])

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args, **kwargs):
        k_dst = self.k_cache[layer_idx]
        v_dst = self.v_cache[layer_idx]
        num_kv_heads, head_dim = key_states.shape[1], key_states.shape[3]
        window = self.sliding_window if self.is_sliding[layer_idx] else 0
        _kv_scatter_kernel[(num_kv_heads,)](
            key_states.contiguous(), value_states.contiguous(),
            k_dst, v_dst, self.pos_gpu,
            k_dst.stride(1), k_dst.stride(2),
            v_dst.stride(1), v_dst.stride(2),
            HEAD_DIM=head_dim, SLIDING_WINDOW=window,
        )
        return k_dst, v_dst

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor:
        return self.conv_states[layer_idx][state_idx]

    def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int, state_idx: int = 0, **kwargs) -> torch.Tensor:
        state = self.conv_states[layer_idx][state_idx]
        count = conv_states.numel()
        _conv_shift_kernel[(triton.cdiv(count, 256),)](state, conv_states.contiguous(), count, 256)
        return state

    def split_scratch(self, num_heads: int, head_dim: int, num_splits: int):
        """Return reusable GPU scratch buffers for Split-KV decode attention (zero per-layer VRAM overhead)."""
        key = (num_heads, head_dim, num_splits)
        bufs = self._split_scratch_bufs.get(key)
        if bufs is None:
            bufs = (
                torch.empty((num_heads, num_splits, head_dim), dtype=torch.float32, device=self.device),
                torch.empty((num_heads, num_splits), dtype=torch.float32, device=self.device),
                torch.empty((num_heads, num_splits), dtype=torch.float32, device=self.device),
            )
            self._split_scratch_bufs[key] = bufs
        return bufs

    def is_recording_past(self, layer_idx: int) -> bool:
        return False


class StaticDecodeRunner:
    """Captures and replays a CUDA Graph for single-token Inkling 2 Mini decoding."""

    def __init__(self, model):
        self.model = model
        self.config = model.config
        self.cache: StaticDecodeCache | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self._step_args_gpu: torch.Tensor | None = None
        self._step_args_cpu: torch.Tensor | None = None
        self.token_gpu: torch.Tensor | None = None
        self.logits_gpu: torch.Tensor | None = None

    def _forward_once(self) -> torch.Tensor:
        text = self.model.model
        cache = self.cache
        pos_gpu = cache.pos_gpu
        hidden_states = text.embed_tokens(self.token_gpu)
        input_dtype = hidden_states.dtype
        use_fused = bool(getattr(text.layers[0], "_fused_loop", False))
        max_blocks = sum(1 for layer in text.layers if layer.is_block_boundary) + 1
        block_buf = torch.empty((1, 1, max_blocks, hidden_states.shape[-1]), dtype=input_dtype, device=hidden_states.device)
        n_blocks = 0

        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        num_loop_layers = loop_end - loop_start

        for decoder_layer in text.layers[:loop_start]:
            extra = {"block_buf": block_buf, "block_count": n_blocks} if use_fused else {}
            new_hidden_states = decoder_layer(
                hidden_states, block_buf[:, :, :n_blocks, :],
                attention_mask=None, relative_distance=None, conv_mask=None,
                cache=cache, position_ids=pos_gpu, **extra,
            )
            if decoder_layer.is_block_boundary:
                if not use_fused:
                    block_buf[:, :, n_blocks, :].copy_(hidden_states)
                n_blocks += 1
            hidden_states = new_hidden_states

        pre_loop_hidden_states = hidden_states
        num_pre_loop_blocks = n_blocks

        first_loop_layer = text.layers[loop_start]
        prelude_attn_in = None
        if use_fused and first_loop_layer.attention_input is not None:
            prelude_attn_in = first_loop_layer.attention_input(block_buf[:, :, :num_pre_loop_blocks, :], pre_loop_hidden_states)
            if len(prelude_attn_in) == 1:
                prelude_attn_in = prelude_attn_in[0]

        for idx, decoder_layer in enumerate(text.layers[loop_start:loop_end]):
            extra = {"block_buf": block_buf, "block_count": n_blocks, "precomputed_attn_in": prelude_attn_in if idx == 0 else None} if use_fused else {}
            new_hidden_states = decoder_layer(
                hidden_states, block_buf[:, :, :n_blocks, :],
                attention_mask=None, relative_distance=None, conv_mask=None,
                cache=cache, position_ids=pos_gpu, **extra,
            )
            if decoder_layer.is_block_boundary:
                if not use_fused:
                    block_buf[:, :, n_blocks, :].copy_(hidden_states)
                n_blocks += 1
            hidden_states = new_hidden_states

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
            for loop_layer_idx, decoder_layer in enumerate(text.layers[loop_start:loop_end]):
                messages = text.message_input(prev_block_buf, previous_hidden_states, loop_layer_idx)
                extra = {"block_buf": block_buf, "block_count": n_blocks, "precomputed_attn_in": prelude_attn_in if loop_layer_idx == 0 else None} if use_fused else {}
                new_hidden_states = decoder_layer(
                    hidden_states, block_buf[:, :, :n_blocks, :], messages,
                    attention_mask=None, relative_distance=None, conv_mask=None,
                    cache=cache, cache_offset=cache_offset, position_ids=pos_gpu, **extra,
                )
                if decoder_layer.is_block_boundary:
                    if not use_fused:
                        block_buf[:, :, n_blocks, :].copy_(hidden_states)
                    n_blocks += 1
                hidden_states = new_hidden_states

        for decoder_layer in text.layers[loop_end:]:
            extra = {"block_buf": block_buf, "block_count": n_blocks} if use_fused else {}
            new_hidden_states = decoder_layer(
                hidden_states, block_buf[:, :, :n_blocks, :],
                attention_mask=None, relative_distance=None, conv_mask=None,
                cache=cache, position_ids=pos_gpu, **extra,
            )
            if decoder_layer.is_block_boundary:
                if not use_fused:
                    block_buf[:, :, n_blocks, :].copy_(hidden_states)
                n_blocks += 1
            hidden_states = new_hidden_states

        hidden_states = text.final_input(block_buf[:, :, :n_blocks, :], hidden_states)[0]
        hidden_states = text.norm(hidden_states).to(input_dtype)
        # Match the reference: apply the final softcap to FP32 logits, not BF16.
        logits = self.model.lm_head(hidden_states).float()
        logits = self.model.logit_softcap(logits)
        return logits

    def _capture(self, full_capacity: int):
        old_cache = self.cache
        self.graph = None
        self.logits_gpu = None
        new_cache = StaticDecodeCache(self.config, full_capacity)
        # Pack (token_id, pos) into one contiguous 16-byte GPU buffer + pinned CPU mirror so each decode
        # step updates both inputs with a single non-blocking H2D copy instead of two fill_() launches.
        self._step_args_gpu = torch.zeros((2,), dtype=torch.long, device="cuda")
        self._step_args_cpu = torch.zeros((2,), dtype=torch.long, pin_memory=True)
        self.token_gpu = self._step_args_gpu[0:1].view(1, 1)
        new_cache.pos_gpu = self._step_args_gpu[1:2].view(1, 1)
        self.cache = new_cache

        # Warmup on a side stream before CUDA Graph capture so Triton/cuBLAS allocations settle.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.cache.pos_gpu.fill_(0)
            for _ in range(2):
                _ = self._forward_once()
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.logits_gpu = self._forward_once()
        self.graph = graph
        return old_cache

    def warmup(self, max_context: int):
        """Pre-capture the CUDA Graph during model load so short and long prompts have instant TTFT."""
        # Full-attention KV for 32K context is only ~1.07 GiB (8 full layers); pre-capturing 32K when
        # ample GPU memory is free eliminates ~250-500 ms mid-request graph recapture stalls.
        free_bytes = torch.cuda.mem_get_info()[0]
        target = 32768 if free_bytes >= 8 * 1024**3 else (16384 if free_bytes >= 4 * 1024**3 else 4096)
        cap = min(max_context, target)
        if self.cache is None or self.cache.full_capacity < cap:
            self._capture(cap)

    def prepare(self, dynamic_cache, prompt_len: int, max_context: int):
        """Ensure static cache capacity fits the prompt + headroom, capture graph once, and seed state."""
        needed = min(max_context, max(4096, prompt_len + 1024))
        if self.cache is None or self.cache.full_capacity < needed:
            cap = 4096
            while cap < needed:
                cap *= 2
            cap = min(cap, max_context)
            self._capture(cap)
        self.cache.load_from_dynamic(dynamic_cache, prompt_len)

    def step(self, token_id: int, pos: int, max_context: int) -> torch.Tensor:
        """Run one single-token decode step via CUDA Graph replay and return logits [1, 1, vocab]."""
        if pos >= self.cache.full_capacity:
            new_cap = min(max_context, max(self.cache.full_capacity * 2, pos + 1024))
            old_cache = self._capture(new_cap)
            self.cache.copy_from_static(old_cache, pos)
            del old_cache
        self._step_args_cpu[0] = token_id
        self._step_args_cpu[1] = pos
        self._step_args_gpu.copy_(self._step_args_cpu, non_blocking=True)
        self.graph.replay()
        return self.logits_gpu

    def clear(self):
        self.graph = None
        self.cache = None
        self._step_args_gpu = None
        self._step_args_cpu = None
        self.token_gpu = None
        self.logits_gpu = None
