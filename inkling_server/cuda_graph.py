"""Static KV/conv cache and CUDA Graph decode + speculative verify runner for Inkling 2 Mini."""

import torch
import triton
import triton.language as tl


@triton.jit
def _kv_scatter_kernel(
    k_src_ptr, v_src_ptr, k_dst_ptr, v_dst_ptr, pos_ptr,
    k_stride_h, k_stride_s,
    v_stride_h, v_stride_s,
    HEAD_DIM: tl.constexpr,
    KV_RING_CAP: tl.constexpr,
):
    head = tl.program_id(0)
    d = tl.arange(0, HEAD_DIM)
    pos = tl.load(pos_ptr).to(tl.int64)
    slot = (pos & (KV_RING_CAP - 1)) if KV_RING_CAP > 0 else pos
    k_val = tl.load(k_src_ptr + head * HEAD_DIM + d)
    v_val = tl.load(v_src_ptr + head * HEAD_DIM + d)
    tl.store(k_dst_ptr + head * k_stride_h + slot * k_stride_s + d, k_val)
    tl.store(v_dst_ptr + head * v_stride_h + slot * v_stride_s + d, v_val)


@triton.jit
def _kv_scatter_multi_kernel(
    k_src_ptr, v_src_ptr, k_dst_ptr, v_dst_ptr, pos_ptr,
    ks_stride_h, ks_stride_t,
    vs_stride_h, vs_stride_t,
    k_stride_h, k_stride_s,
    v_stride_h, v_stride_s,
    Q_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_RING_CAP: tl.constexpr,
):
    """Scatter Q_LEN tokens of K/V into static cache at positions pos0 .. pos0 + Q_LEN - 1."""
    head = tl.program_id(0)
    t = tl.program_id(1)
    d = tl.arange(0, HEAD_DIM)
    pos = tl.load(pos_ptr).to(tl.int64) + t
    slot = (pos & (KV_RING_CAP - 1)) if KV_RING_CAP > 0 else pos
    k_val = tl.load(k_src_ptr + head * ks_stride_h + t * ks_stride_t + d)
    v_val = tl.load(v_src_ptr + head * vs_stride_h + t * vs_stride_t + d)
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


@triton.jit
def _conv_commit_flat_kernel(
    stage_ptr, state_ptr,
    k_accept,
    TOTAL_C: tl.constexpr,
    STAGE_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-launch commit of all 192 conv states: state[c, 0..3] = stage[c, k_accept..k_accept+3]."""
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = c < TOTAL_C
    for j in tl.static_range(4):
        v = tl.load(stage_ptr + c * STAGE_W + (k_accept + j), mask=mask, other=0.0)
        tl.store(state_ptr + c * 4 + j, v, mask=mask)


class StaticDecodeCache:
    """Fixed-address ring/append KV + in-place conv cache compatible with CUDA Graph capture and verify rollback."""

    def __init__(self, config, full_capacity: int, device="cuda", dtype=torch.bfloat16):
        self.config = config
        self.full_capacity = int(full_capacity)
        self.sliding_window = int(config.sliding_window_size)
        # Double SWA ring capacity (2048 for SWA=1024) so rejected speculative verify tokens at pos+k..pos+7
        # NEVER overwrite still-live older tokens at (pos - 1023)..pos — zero KV rollback needed!
        self.swa_ring_cap = self.sliding_window * 2
        self.device = torch.device(device)
        self.dtype = dtype

        n_phys = config.num_hidden_layers
        loop_start = config.loop_layer_index_start
        loop_end = config.loop_layer_index_end
        n_loop = loop_end - loop_start
        self.num_slots = n_phys + (config.loop_num_passes - 1) * n_loop

        self.pos_gpu = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.verify_pos0_gpu = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._split_scratch_bufs: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._verify_split_scratch_bufs: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.is_sliding = []
        self.k_cache = []
        self.v_cache = []
        self.conv_states: list[dict[int, torch.Tensor]] = []
        self._conv_flat_state: torch.Tensor | None = None
        self._conv_flat_stage: torch.Tensor | None = None
        self._conv_total_c: int = 0
        self._conv_offsets: list[dict[int, tuple[int, int]]] = []
        self.conv_verify_stage: list[dict[int, torch.Tensor]] | None = None
        self._conv_verify_block_size: int = 0

        # Compute flat channel offsets so all 192 conv states live in ONE contiguous tensor (enables 1-kernel commit_verify!).
        cursor = 0
        for slot in range(self.num_slots):
            phys = slot if slot < n_phys else loop_start + (slot - n_phys) % n_loop
            sliding = config.layer_types[phys] == "hybrid_sliding"
            self.is_sliding.append(sliding)
            kv_heads = config.swa_num_key_value_heads if sliding else config.num_key_value_heads
            head_dim = config.swa_head_dim if sliding else config.head_dim
            kv_cap = self.swa_ring_cap if sliding else self.full_capacity
            self.k_cache.append(torch.empty((1, kv_heads, kv_cap, head_dim), dtype=dtype, device=self.device))
            self.v_cache.append(torch.empty((1, kv_heads, kv_cap, head_dim), dtype=dtype, device=self.device))
            kv_hidden = kv_heads * head_dim
            dims = (kv_hidden, kv_hidden, config.hidden_size, config.hidden_size)
            offs = {}
            for cidx, ch in enumerate(dims):
                offs[cidx] = (cursor, ch)
                cursor += ch
            self._conv_offsets.append(offs)

        self._conv_total_c = cursor
        self._conv_flat_state = torch.zeros((cursor, config.sconv_kernel_size), dtype=torch.float32, device=self.device)
        for slot in range(self.num_slots):
            slot_map = {}
            for cidx, (start_c, ch) in self._conv_offsets[slot].items():
                slot_map[cidx] = self._conv_flat_state[start_c:start_c + ch].unsqueeze(0)
            self.conv_states.append(slot_map)

    def ensure_verify_conv_stage(self, block_size: int):
        """Allocate ONE flat [total_C, 4 + block_size] FP32 staging buffer (~10 MB) for 1-kernel verify commit."""
        if self.conv_verify_stage is not None and self._conv_verify_block_size == block_size:
            return
        stage_w = int(self.config.sconv_kernel_size) + int(block_size)
        self._conv_flat_stage = torch.zeros((self._conv_total_c, stage_w), dtype=torch.float32, device=self.device)
        stages = []
        for slot in range(self.num_slots):
            slot_map = {}
            for cidx, (start_c, ch) in self._conv_offsets[slot].items():
                slot_map[cidx] = self._conv_flat_stage[start_c:start_c + ch].unsqueeze(0)
            stages.append(slot_map)
        self.conv_verify_stage = stages
        self._conv_verify_block_size = int(block_size)

    def get_verify_conv_stage(self, layer_idx: int, state_idx: int, block_size: int) -> torch.Tensor:
        """Return preallocated [1, C, 4 + block_size] stage slice for fused conv+stage during verify."""
        if self.conv_verify_stage is None or self._conv_verify_block_size != block_size:
            self.ensure_verify_conv_stage(block_size)
        return self.conv_verify_stage[layer_idx][state_idx]

    def commit_verify(self, num_accepted: int):
        """Advance every conv state to the exact window ending at accepted token num_accepted - 1 in 1 Triton launch (~20 us)."""
        if self._conv_flat_stage is None or num_accepted <= 0:
            return
        k = int(num_accepted)
        if k > self._conv_verify_block_size:
            raise ValueError(f"num_accepted ({k}) exceeds verify block_size ({self._conv_verify_block_size})")
        stage_w = int(self.config.sconv_kernel_size) + self._conv_verify_block_size
        _conv_commit_flat_kernel[(triton.cdiv(self._conv_total_c, 256),)](
            self._conv_flat_stage, self._conv_flat_state, k,
            TOTAL_C=self._conv_total_c, STAGE_W=stage_w, BLOCK=256, num_warps=4,
        )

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
                # covering logical positions [prompt_len - L .. prompt_len - 1].
                start_pos = prompt_len - length
                first_ring = start_pos & (self.swa_ring_cap - 1)
                first_chunk = min(length, self.swa_ring_cap - first_ring)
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
        num_kv_heads, q_len, head_dim = key_states.shape[1], key_states.shape[2], key_states.shape[3]
        ring_cap = self.swa_ring_cap if self.is_sliding[layer_idx] else 0
        if q_len == 1:
            _kv_scatter_kernel[(num_kv_heads,)](
                key_states.contiguous(), value_states.contiguous(),
                k_dst, v_dst, self.pos_gpu,
                k_dst.stride(1), k_dst.stride(2),
                v_dst.stride(1), v_dst.stride(2),
                HEAD_DIM=head_dim, KV_RING_CAP=ring_cap,
            )
        else:
            ks = key_states if key_states.stride(-1) == 1 else key_states.contiguous()
            vs = value_states if value_states.stride(-1) == 1 else value_states.contiguous()
            _kv_scatter_multi_kernel[(num_kv_heads, q_len)](
                ks, vs, k_dst, v_dst, self.verify_pos0_gpu,
                ks.stride(1), ks.stride(2),
                vs.stride(1), vs.stride(2),
                k_dst.stride(1), k_dst.stride(2),
                v_dst.stride(1), v_dst.stride(2),
                Q_LEN=q_len, HEAD_DIM=head_dim, KV_RING_CAP=ring_cap,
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

    def verify_split_scratch(self, num_heads: int, head_dim: int, q_len: int, num_splits: int):
        """Return reusable GPU scratch buffers for multi-token Split-KV verify attention."""
        key = (num_heads, head_dim, q_len, num_splits)
        bufs = self._verify_split_scratch_bufs.get(key)
        if bufs is None:
            rows = q_len * num_heads
            bufs = (
                torch.empty((rows, num_splits, head_dim), dtype=torch.float32, device=self.device),
                torch.empty((rows, num_splits), dtype=torch.float32, device=self.device),
                torch.empty((rows, num_splits), dtype=torch.float32, device=self.device),
            )
            self._verify_split_scratch_bufs[key] = bufs
        return bufs

    def is_recording_past(self, layer_idx: int) -> bool:
        return False


class StaticDecodeRunner:
    """Captures and replays CUDA Graphs for single-token (M=1) decode and multi-token (M=8) speculative verify."""

    def __init__(self, model):
        self.model = model
        self.config = model.config
        self.cache: StaticDecodeCache | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self._step_args_gpu: torch.Tensor | None = None
        self._step_args_cpu: torch.Tensor | None = None
        self.token_gpu: torch.Tensor | None = None
        self.logits_gpu: torch.Tensor | None = None

        # Multi-token speculative verify CUDA Graph state (optional, enabled when DFlash 2 is loaded).
        self.verify_block_size: int = 0
        self.verify_tap_visits: tuple[int, ...] = (5, 23, 41, 48)
        self.verify_graph: torch.cuda.CUDAGraph | None = None
        self._verify_args_gpu: torch.Tensor | None = None
        self._verify_args_cpu: torch.Tensor | None = None
        self.verify_tokens_gpu: torch.Tensor | None = None
        self.verify_pos_gpu: torch.Tensor | None = None
        self.verify_logits_gpu: torch.Tensor | None = None
        self.verify_taps_gpu: torch.Tensor | None = None

    @property
    def has_verify_graph(self) -> bool:
        return self.verify_graph is not None and self.verify_block_size > 1

    def _forward_block(self, tokens_gpu: torch.Tensor, pos_gpu: torch.Tensor, taps_out: torch.Tensor | None = None) -> torch.Tensor:
        text = self.model.model
        cache = self.cache
        q_len = tokens_gpu.shape[1]
        hidden_states = text.embed_tokens(tokens_gpu)
        input_dtype = hidden_states.dtype
        use_fused = bool(getattr(text.layers[0], "_fused_loop", False))
        max_blocks = sum(1 for layer in text.layers if layer.is_block_boundary) + 1
        block_buf = torch.empty((1, q_len, max_blocks, hidden_states.shape[-1]), dtype=input_dtype, device=hidden_states.device)
        n_blocks = 0

        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        num_loop_layers = loop_end - loop_start
        tap_map = {v: i for i, v in enumerate(self.verify_tap_visits[:-1])} if taps_out is not None else None
        visit = 0

        def _maybe_tap(v: int, hs: torch.Tensor):
            if tap_map is not None:
                slot = tap_map.get(v)
                if slot is not None:
                    taps_out[slot].copy_(hs)

        for decoder_layer in text.layers[:loop_start]:
            _maybe_tap(visit, hidden_states)
            text._active_visit = visit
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
            visit += 1

        pre_loop_hidden_states = hidden_states
        num_pre_loop_blocks = n_blocks

        first_loop_layer = text.layers[loop_start]
        prelude_attn_in = None
        if use_fused and first_loop_layer.attention_input is not None:
            prelude_attn_in = first_loop_layer.attention_input(block_buf[:, :, :num_pre_loop_blocks, :], pre_loop_hidden_states)
            if len(prelude_attn_in) == 1:
                prelude_attn_in = prelude_attn_in[0]

        for idx, decoder_layer in enumerate(text.layers[loop_start:loop_end]):
            _maybe_tap(visit, hidden_states)
            text._active_visit = visit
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
            visit += 1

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
                _maybe_tap(visit, hidden_states)
                text._active_visit = visit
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
                visit += 1

        for decoder_layer in text.layers[loop_end:]:
            _maybe_tap(visit, hidden_states)
            text._active_visit = visit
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
            visit += 1

        text._active_visit = -1
        hidden_states = text.final_input(block_buf[:, :, :n_blocks, :], hidden_states)[0]
        hidden_states = text.norm(hidden_states).to(input_dtype)
        if taps_out is not None:
            taps_out[-1].copy_(hidden_states)
        # Match the reference: apply the final softcap to FP32 logits, not BF16.
        logits = self.model.lm_head(hidden_states).float()
        logits = self.model.logit_softcap(logits)
        return logits

    def _forward_once(self) -> torch.Tensor:
        return self._forward_block(self.token_gpu, self.cache.pos_gpu, taps_out=None)

    def _capture_verify_graph(self):
        """Capture the M=block_size speculative verify CUDA Graph sharing self.cache."""
        b = self.verify_block_size
        if b <= 1 or self.cache is None:
            self.verify_graph = None
            return
        self.verify_graph = None
        self.verify_logits_gpu = None
        self.cache.ensure_verify_conv_stage(b)

        # Pack [tok_0..tok_{b-1}, pos_0..pos_{b-1}] into one contiguous pinned/GPU buffer.
        self._verify_args_gpu = torch.zeros((2 * b,), dtype=torch.long, device="cuda")
        self._verify_args_cpu = torch.zeros((2 * b,), dtype=torch.long, pin_memory=True)
        self.verify_tokens_gpu = self._verify_args_gpu[:b].view(1, b)
        self.verify_pos_gpu = self._verify_args_gpu[b:2 * b].view(1, b)
        self.cache.verify_pos0_gpu = self._verify_args_gpu[b:b + 1].view(1, 1)
        n_taps = len(self.verify_tap_visits)
        self.verify_taps_gpu = torch.empty(
            (n_taps, 1, b, self.config.hidden_size),
            dtype=self.cache.dtype, device="cuda",
        )

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._verify_args_gpu[b:2 * b].copy_(torch.arange(b, dtype=torch.long, device="cuda"))
            for _ in range(2):
                _ = self._forward_block(self.verify_tokens_gpu, self.verify_pos_gpu, taps_out=self.verify_taps_gpu)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.verify_logits_gpu = self._forward_block(
                self.verify_tokens_gpu, self.verify_pos_gpu, taps_out=self.verify_taps_gpu
            )
        self.verify_graph = graph

    def _capture(self, full_capacity: int):
        old_cache = self.cache
        self.graph = None
        self.verify_graph = None
        self.logits_gpu = None
        self.verify_logits_gpu = None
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

        if self.verify_block_size > 1:
            self._capture_verify_graph()
        return old_cache

    def enable_verify(self, block_size: int = 8, tap_visits: tuple[int, ...] = (5, 23, 41, 48)):
        """Enable and capture the multi-token verify CUDA Graph (shared cache with M=1 decode graph)."""
        self.verify_block_size = int(block_size)
        self.verify_tap_visits = tuple(int(v) for v in tap_visits)
        if self.cache is not None:
            self._capture_verify_graph()

    def disable_verify(self):
        """Release verify CUDA Graph and staging buffers when speculative decoding is turned off."""
        self.verify_block_size = 0
        self.verify_graph = None
        self.verify_logits_gpu = None
        self.verify_taps_gpu = None
        self.verify_tokens_gpu = None
        self.verify_pos_gpu = None
        self._verify_args_gpu = None
        self._verify_args_cpu = None
        if self.cache is not None:
            self.cache.conv_verify_stage = None
            self.cache._conv_flat_stage = None
            self.cache._conv_verify_block_size = 0

    def recapture(self):
        """Re-capture M=1 and verify CUDA Graphs in place after kernel-mode changes (idle only)."""
        if self.cache is None:
            return
        cap = self.cache.full_capacity
        self.graph = None
        self.verify_graph = None
        self.cache = None
        self._capture(cap)

    def warmup(self, max_context: int):
        """Pre-capture the CUDA Graph during model load so short and long prompts have instant TTFT."""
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

    def verify_step(
        self,
        token_ids: list[int] | torch.Tensor,
        pos: int,
        max_context: int,
        anchor_token: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one M=block_size speculative verify step via CUDA Graph replay.

        Returns (logits_gpu [1, M, vocab], taps_gpu [4, 1, M, hidden_size]).
        Caller MUST call self.cache.commit_verify(num_accepted) afterward to commit conv states!
        When anchor_token is provided and token_ids is a CUDA tensor of length M-1 (draft tokens),
        copies draft tokens device-to-device with zero GPU-CPU sync!
        """
        b = self.verify_block_size
        if not self.has_verify_graph:
            raise RuntimeError("Verify CUDA Graph is not enabled.")
        if pos + b > self.cache.full_capacity:
            new_cap = min(max_context, max(self.cache.full_capacity * 2, pos + b + 1024))
            old_cache = self._capture(new_cap)
            self.cache.copy_from_static(old_cache, pos)
            del old_cache
        if anchor_token is not None and isinstance(token_ids, torch.Tensor) and token_ids.is_cuda:
            if token_ids.numel() != b - 1:
                raise ValueError(f"Expected {b - 1} draft tokens, got {token_ids.numel()}")
            self._verify_args_cpu[0] = int(anchor_token)
            for i in range(b):
                self._verify_args_cpu[b + i] = pos + i
            # Copy anchor + positions H2D, then D2D copy draft tokens into slots 1..b-1 (zero host sync!).
            self._verify_args_gpu[0:1].copy_(self._verify_args_cpu[0:1], non_blocking=True)
            self._verify_args_gpu[b:2 * b].copy_(self._verify_args_cpu[b:2 * b], non_blocking=True)
            self._verify_args_gpu[1:b].copy_(token_ids.reshape(-1).to(torch.long))
        else:
            if isinstance(token_ids, torch.Tensor):
                tok_list = token_ids.reshape(-1).tolist()
            else:
                tok_list = list(token_ids)
            if len(tok_list) != b:
                raise ValueError(f"Expected {b} token_ids for verify_step, got {len(tok_list)}")
            for i in range(b):
                self._verify_args_cpu[i] = int(tok_list[i])
                self._verify_args_cpu[b + i] = pos + i
            self._verify_args_gpu.copy_(self._verify_args_cpu, non_blocking=True)
        self.verify_graph.replay()
        return self.verify_logits_gpu, self.verify_taps_gpu

    def clear(self):
        self.graph = None
        self.verify_graph = None
        self.cache = None
        self._step_args_gpu = None
        self._step_args_cpu = None
        self._verify_args_gpu = None
        self._verify_args_cpu = None
        self.token_gpu = None
        self.logits_gpu = None
        self.verify_tokens_gpu = None
        self.verify_pos_gpu = None
        self.verify_logits_gpu = None
        self.verify_taps_gpu = None
