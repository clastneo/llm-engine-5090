// Clean standalone extern "C" CUDA ABI for llm5090 (zero Inkling dependencies).

pub const CSampleConfig = extern struct {
    inv_temp: f32 = 0.0,
    top_p: f32 = 0.95,
    top_k: i32 = 0,
    pad: u32 = 0,
    seed: u64 = 0,
};

pub const CLinearWeight = extern struct {
    kind: u8 = 0,
    rows: i32 = 0,
    cols: i32 = 0,
    data: ?*anyopaque = null,
    scales: ?[*]u8 = null,
    row_scales: ?[*]f32 = null,
    global_scale: f32 = 1.0,
};

// --- CUDA Runtime Primitives ---
pub extern "c" fn le5090_cuda_malloc(ptr: *?*anyopaque, bytes: usize) i32;
pub extern "c" fn le5090_cuda_free(ptr: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_malloc_host_pinned(ptr: *?*anyopaque, bytes: usize, mapped: u8) i32;
pub extern "c" fn le5090_cuda_free_host(ptr: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_host_get_device_pointer(dev_ptr: *?*anyopaque, host_ptr: *anyopaque) i32;
pub extern "c" fn le5090_cuda_memcpy_h2d(dst: *anyopaque, src: *const anyopaque, bytes: usize) i32;
pub extern "c" fn le5090_cuda_memcpy_d2h(dst: *anyopaque, src: *const anyopaque, bytes: usize) i32;
pub extern "c" fn le5090_cuda_memcpy_h2d_async(dst: *anyopaque, src: *const anyopaque, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_memcpy_d2h_async(dst: *anyopaque, src: *const anyopaque, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_memcpy_d2d_async(dst: *anyopaque, src: *const anyopaque, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn qwen38_bf16_to_fp8_rowwise(src_bf16: *const anyopaque, dst_fp8: *anyopaque, row_scales: [*]f32, rows: i32, cols: i32) void;
pub extern "c" fn le5090_cuda_memset_async(dst: *anyopaque, value: i32, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_device_sync() i32;
pub extern "c" fn le5090_cuda_stream_create(out_stream: *?*anyopaque) i32;
pub extern "c" fn le5090_cuda_stream_destroy(stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_stream_sync(stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_graph_begin(stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_graph_end_instantiate(stream: ?*anyopaque, out_exec: *?*anyopaque) i32;
pub extern "c" fn le5090_cuda_graph_launch(exec: ?*anyopaque, stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_graph_destroy(exec: ?*anyopaque) i32;

// --- Linear GEMV & cuBLAS Prefill GEMM ---
pub extern "c" fn le5090_launch_linear_h(
    w: *const CLinearWeight,
    x_h: *const anyopaque,
    y: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn le5090_launch_prefill_gemm_h(
    w: *const CLinearWeight,
    x_h: *const anyopaque,
    y: [*]f32,
    w_f16_scratch: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn le5090_launch_fused_gate_up_swiglu_b1(
    w_gate: *const CLinearWeight,
    w_up: *const CLinearWeight,
    x_h: *const anyopaque,
    out_h: *anyopaque,
    stream: ?*anyopaque,
) void;
pub extern "c" fn le5090_launch_fused_gate_up_swiglu(
    w_gate: *const CLinearWeight,
    w_up: *const CLinearWeight,
    x_h: *const anyopaque,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_mtp_prep_fc_f16(
    emb_f32: [*]const f32,
    hid_f32: [*]const f32,
    w_emb: *const anyopaque,
    w_hid: *const anyopaque,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn le5090_launch_fused_gdn_in_proj_b1(
    w_qkv: *const CLinearWeight,
    w_z: *const CLinearWeight,
    w_a: *const anyopaque,
    w_b: *const anyopaque,
    x_h: *const anyopaque,
    out_qkv: [*]f32,
    out_z: [*]f32,
    out_a: [*]f32,
    out_b: [*]f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn le5090_launch_fused_full_qkv_b1(
    w_q: *const CLinearWeight,
    w_k: *const CLinearWeight,
    w_v: *const CLinearWeight,
    x_h: *const anyopaque,
    out_q: [*]f32,
    out_k: [*]f32,
    out_v: [*]f32,
    stream: ?*anyopaque,
) void;

// --- Qwen3.8-27B Blackwell Kernels ---
pub extern "c" fn qwen38_fill_f32(dst: [*]f32, val: f32, n: i32) void;
pub extern "c" fn qwen38_bf16_to_f32(src: *const anyopaque, dst: [*]f32, n: i32) void;
pub extern "c" fn qwen38_add_pos(d_pos: *i32, delta: i32, stream: ?*anyopaque) void;
pub extern "c" fn qwen38_bf16_linear_h(
    w: *const anyopaque,
    x_h: *const anyopaque,
    y: [*]f32,
    n: i32,
    k: i32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_embed_lookup(
    embed: *const anyopaque,
    tokens: [*]const i32,
    out: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_rmsnorm_f16(
    x: [*]const f32,
    w: *const anyopaque,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_rmsnorm_f32_f16(
    x: [*]const f32,
    w: *const anyopaque,
    out_h: *anyopaque,
    out_f: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_gdn_conv1d_silu(
    qkv: [*]f32,
    conv_w: [*]const f32,
    conv_state: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_gdn_recurrent(
    qkv: [*]const f32,
    a_proj: [*]const f32,
    b_proj: [*]const f32,
    a_log: [*]const f32,
    dt_bias: [*]const f32,
    state: [*]f32,
    out: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_gdn_norm_gate_f16(
    o: [*]const f32,
    z: [*]const f32,
    norm_w: [*]const f32,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub const CVisionBlock = extern struct {
    norm1_w: ?*const anyopaque = null,
    norm1_b: ?*const anyopaque = null,
    qkv_w: ?*const anyopaque = null,
    qkv_b: ?*const anyopaque = null,
    proj_w: ?*const anyopaque = null,
    proj_b: ?*const anyopaque = null,
    norm2_w: ?*const anyopaque = null,
    norm2_b: ?*const anyopaque = null,
    fc1_w: ?*const anyopaque = null,
    fc1_b: ?*const anyopaque = null,
    fc2_w: ?*const anyopaque = null,
    fc2_b: ?*const anyopaque = null,
};

pub const CVisionWeights = extern struct {
    patch_w: ?*const anyopaque = null,
    patch_b: ?*const anyopaque = null,
    pos_embed: ?*const anyopaque = null,
    blocks: [27]CVisionBlock = @splat(.{}),
    merger_norm_w: ?*const anyopaque = null,
    merger_norm_b: ?*const anyopaque = null,
    merger_fc1_w: ?*const anyopaque = null,
    merger_fc1_b: ?*const anyopaque = null,
    merger_fc2_w: ?*const anyopaque = null,
    merger_fc2_b: ?*const anyopaque = null,
};

pub const CVisionScratch = extern struct {
    patches_bf16: ?*anyopaque = null,
    hidden_f32: ?[*]f32 = null,
    norm_bf16: ?*anyopaque = null,
    qkv_f32: ?[*]f32 = null,
    attn_bf16: ?*anyopaque = null,
    mlp_f32: ?[*]f32 = null,
    mlp_bf16: ?*anyopaque = null,
    out_f32: ?[*]f32 = null,
};

pub extern "c" fn qwen38_vision_encode_frame_pair(
    w: *const CVisionWeights,
    sc: *const CVisionScratch,
    h_p: i32,
    w_p: i32,
    stream: ?*anyopaque,
) void;

pub extern "c" fn qwen38_full_attn_prep_store(
    qg: [*]const f32,
    k_in: [*]const f32,
    v_in: [*]const f32,
    q_norm_w: *const anyopaque,
    k_norm_w: *const anyopaque,
    q_out: [*]f32,
    k_cache: *anyopaque,
    v_cache: *anyopaque,
    k_scale: ?*anyopaque,
    v_scale: ?*anyopaque,
    kv_fmt: i32,
    kv_cap: i32,
    batch_size: i32,
    d_pos: *const i32,
    d_pos3: ?[*]const i32,
    d_rope_delta: ?*const i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_full_attn_decode(
    q_in: [*]const f32,
    qg: [*]const f32,
    k_cache: *const anyopaque,
    v_cache: *const anyopaque,
    k_scale: ?*const anyopaque,
    v_scale: ?*const anyopaque,
    kv_fmt: i32,
    split_buf: [*]f32,
    out_h: *anyopaque,
    batch_size: i32,
    d_pos: *const i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_full_attn_prefill(
    q_in: [*]const f32,
    qg: [*]const f32,
    k_cache: *const anyopaque,
    v_cache: *const anyopaque,
    k_scale: ?*const anyopaque,
    v_scale: ?*const anyopaque,
    kv_fmt: i32,
    out_h: *anyopaque,
    batch_size: i32,
    d_pos: *const i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_swiglu_f16(
    gate: [*]const f32,
    up: [*]const f32,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_res_add_ablate(
    x: [*]f32,
    y: [*]const f32,
    abl_r: ?[*]const f32,
    abl_d: ?[*]const f32,
    abl_p: ?[*]const f32,
    dump_last: ?[*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_res_add_ablate_rmsnorm_f16(
    x: [*]f32,
    y: [*]const f32,
    next_norm_w: *const anyopaque,
    out_h: *anyopaque,
    abl_r: ?[*]const f32,
    abl_d: ?[*]const f32,
    abl_p: ?[*]const f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_lm_head_sample(
    unembed: *const CLinearWeight,
    x_h: *const anyopaque,
    out_tokens: [*]i32,
    out_logits: ?[*]f32,
    scratch_val: [*]f32,
    scratch_idx: [*]i32,
    sample_cfg: ?*const CSampleConfig,
    d_pos: *const i32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
