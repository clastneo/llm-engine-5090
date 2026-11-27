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
pub extern "c" fn le5090_cuda_mem_get_info(free_bytes: *usize, total_bytes: *usize) i32;
pub extern "c" fn le5090_cuda_set_device_yield() i32;
pub extern "c" fn le5090_cuda_malloc_host_pinned(ptr: *?*anyopaque, bytes: usize, mapped: u8) i32;
pub extern "c" fn le5090_cuda_free_host(ptr: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_host_get_device_pointer(dev_ptr: *?*anyopaque, host_ptr: *anyopaque) i32;
pub extern "c" fn le5090_cuda_memcpy_h2d(dst: *anyopaque, src: *const anyopaque, bytes: usize) i32;
pub extern "c" fn le5090_cuda_memcpy_d2h(dst: *anyopaque, src: *const anyopaque, bytes: usize) i32;
pub extern "c" fn le5090_cuda_memcpy_h2d_async(dst: *anyopaque, src: *const anyopaque, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_memcpy_d2h_async(dst: *anyopaque, src: *const anyopaque, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_memcpy_d2d_async(dst: *anyopaque, src: *const anyopaque, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn qwen38_bf16_to_fp8_rowwise(src_bf16: *const anyopaque, dst_fp8: *anyopaque, row_scales: [*]f32, rows: i32, cols: i32) void;
pub extern "c" fn le5090_pack_bf16_to_nvfp4(
    src_bf16: *const anyopaque,
    dst_data: *anyopaque,
    dst_scales: [*]u8,
    d_amax: *f32,
    rows: i32,
    cols: i32,
) f32;
pub extern "c" fn le5090_cuda_memset_async(dst: *anyopaque, value: i32, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_device_sync() i32;
pub extern "c" fn le5090_cuda_stream_create(out_stream: *?*anyopaque) i32;
pub extern "c" fn le5090_cuda_stream_destroy(stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_stream_sync(stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_event_create(out_event: *?*anyopaque) i32;
pub extern "c" fn le5090_cuda_event_destroy(event: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_event_record(event: ?*anyopaque, stream: ?*anyopaque) i32;
pub extern "c" fn le5090_cuda_stream_wait_event(stream: ?*anyopaque, event: ?*anyopaque) i32;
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
pub extern "c" fn le5090_launch_fused_gdn_in_proj(
    w_qkv: *const CLinearWeight,
    w_z: *const CLinearWeight,
    w_a: *const anyopaque,
    w_b: *const anyopaque,
    x_h: *const anyopaque,
    out_qkv: [*]f32,
    out_z: [*]f32,
    out_a: [*]f32,
    out_b: [*]f32,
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
pub extern "c" fn le5090_launch_fused_full_qkv(
    w_q: *const CLinearWeight,
    w_k: *const CLinearWeight,
    w_v: *const CLinearWeight,
    x_h: *const anyopaque,
    out_q: [*]f32,
    out_k: [*]f32,
    out_v: [*]f32,
    batch_size: i32,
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
pub extern "c" fn le5090_launch_fused_fp8_qkv(
    w_q: *const CLinearWeight,
    w_k: *const CLinearWeight,
    w_v: *const CLinearWeight,
    x_h: *const anyopaque,
    out_q: [*]f32,
    out_k: [*]f32,
    out_v: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;

// --- Qwen3.8-27B Blackwell Kernels ---
pub extern "c" fn qwen38_fill_f32(dst: [*]f32, val: f32, n: i32) void;
pub extern "c" fn qwen38_bf16_to_f32(src: *const anyopaque, dst: [*]f32, n: i32) void;
pub extern "c" fn qwen38_add_pos(d_pos: *i32, delta: i32, stream: ?*anyopaque) void;
pub extern "c" fn qwen38_set_pos(d_pos: *i32, val: i32, stream: ?*anyopaque) void;
pub extern "c" fn qwen38_mtp_chain_token(
    d_out_tokens: [*]const i32,
    d_tokens: [*]i32,
    d_draft_buf: [*]i32,
    step_idx: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_mtp_prep_step(
    d_pos: *const i32,
    d_mtp_pos: *i32,
    d_tokens: [*]const i32,
    d_anchor: *i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_mtp_assemble_verify(
    d_anchor: *const i32,
    d_drafts: [*]const i32,
    d_tokens: [*]i32,
    k: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn qwen38_gdn_replay_all48(
    hist_qkv: [*]f32,
    hist_a: [*]const f32,
    hist_b: [*]const f32,
    conv_w_ptrs: *const anyopaque,
    a_log_ptrs: *const anyopaque,
    dt_bias_ptrs: *const anyopaque,
    snap_conv_base: *const anyopaque,
    conv_base: *anyopaque,
    conv_stride_bytes: usize,
    snap_rec_base: *const anyopaque,
    rec_base: *anyopaque,
    rec_stride_bytes: usize,
    keep_count: i32,
    hist_stride_b: i32,
    stream: ?*anyopaque,
) void;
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

// --- Inkling-2-Mini (Inkling2Loop) Blackwell Kernels ---
pub const CInk2DsparkLayerWeights = extern struct {
    is_local: i32 = 0,
    input_norm: ?*anyopaque = null,
    post_norm: ?*anyopaque = null,
    dflare_norm: ?*anyopaque = null,
    q_norm: ?*anyopaque = null,
    k_norm: ?*anyopaque = null,
    k_norm_ctx: ?*anyopaque = null,
    w_qkv: CLinearWeight = .{},
    w_o: CLinearWeight = .{},
    w_gu: CLinearWeight = .{},
    w_down: CLinearWeight = .{},
    w_kv_ctx: CLinearWeight = .{},
};

pub const CInk2DsparkWeights = extern struct {
    loaded: i32 = 0,
    draft_vocab_size: i32 = 0,
    fuse_alpha: ?[*]f32 = null,
    mask_embed: ?*anyopaque = null,
    norm_w: ?*anyopaque = null,
    markov_dflare_norm: ?*anyopaque = null,
    markov_w1: ?*anyopaque = null,
    rnn_bias: ?*anyopaque = null,
    rnn_w_sp: ?*anyopaque = null,
    rnn_w_h: ?*anyopaque = null,
    rnn_w_f: ?*anyopaque = null,
    hidden_out_w: ?*anyopaque = null,
    hidden_out_b: ?*anyopaque = null,
    unembed_draft: CLinearWeight = .{},
    fold_w: CLinearWeight = .{},
    fold_b: ?[*]f32 = null,
    draft_vocab_ids: ?[*]i32 = null,
    inv_draft_vocab_ids: ?[*]i32 = null,
    layers: [3]CInk2DsparkLayerWeights = @splat(.{}),
};

pub extern "c" fn ink2_set_pos(d_pos: *i32, val: i32, stream: ?*anyopaque) void;
pub extern "c" fn ink2_rollback_conv_if_needed(
    conv_base: *anyopaque,
    conv_hist_base: *const anyopaque,
    d_num_acc: *const i32,
    batch_b: i32,
    conv_total_bytes: usize,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_embed_norm(
    embed: *const anyopaque,
    norm_w: *const anyopaque,
    tokens: [*]const i32,
    out: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_rmsnorm_f16(
    x: [*]const f32,
    norm_w: *const anyopaque,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_attn_res(
    block_states: [*]const f32,
    n_blocks: i32,
    block_stride_tokens: i32,
    partial: [*]const f32,
    queries: [*]const f32,
    num_queries: i32,
    out: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_attn_res_norm_f16(
    block_states: [*]const f32,
    n_blocks: i32,
    block_stride_tokens: i32,
    partial: [*]const f32,
    query: [*]const f32,
    norm_w: *const anyopaque,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_attn_res_norm_f32_f16(
    block_states: [*]const f32,
    n_blocks: i32,
    block_stride_tokens: i32,
    partial: [*]const f32,
    query: [*]const f32,
    norm_w: *const anyopaque,
    out_f32: [*]f32,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_message_gate_qkv_norm_f16(
    hq: [*]const f32,
    hk: [*]const f32,
    hv: [*]const f32,
    mq: [*]const f32,
    mk: [*]const f32,
    mv: [*]const f32,
    wdn_q: *const anyopaque,
    wfg_q: *const anyopaque,
    wgn_q: *const anyopaque,
    nw_q: *const anyopaque,
    wdn_k: *const anyopaque,
    wfg_k: *const anyopaque,
    wgn_k: *const anyopaque,
    nw_k: *const anyopaque,
    wdn_v: *const anyopaque,
    wfg_v: *const anyopaque,
    wgn_v: *const anyopaque,
    nw_v: *const anyopaque,
    scratch_bf16: *anyopaque,
    scratch_z: [*]f32,
    scratch_out: [*]f32,
    oq_h: *anyopaque,
    ok_h: *anyopaque,
    ov_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_message_gate_norm_f16(
    h_in: [*]const f32,
    m_in: [*]const f32,
    w_dn: *const anyopaque,
    w_fg: *const anyopaque,
    w_gn: *const anyopaque,
    norm_w: *const anyopaque,
    scratch_bf16: *anyopaque,
    scratch_z: [*]f32,
    scratch_out: [*]f32,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_linear_h(
    w: *const CLinearWeight,
    x_h: *const anyopaque,
    y: [*]f32,
    bf16_scratch: *anyopaque,
    w_bf16_scratch: ?*anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_bf16_linear_h(
    w: *const anyopaque,
    x_h: *const anyopaque,
    y: [*]f32,
    bf16_scratch: *anyopaque,
    n: i32,
    k: i32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_fused_attn_projs(
    wq: *const CLinearWeight,
    wk: *const CLinearWeight,
    wv: *const CLinearWeight,
    wr: *const CLinearWeight,
    wg: *const CLinearWeight,
    wsink: *const anyopaque,
    wk_dyn: ?*const anyopaque,
    wv_dyn: ?*const anyopaque,
    xq_h: *const anyopaque,
    xk_h: *const anyopaque,
    xv_h: *const anyopaque,
    out_q: [*]f32,
    out_k: [*]f32,
    out_v: [*]f32,
    out_r: [*]f32,
    out_g: [*]f32,
    out_sink: [*]f32,
    out_k_dyn: ?[*]f32,
    out_v_dyn: ?[*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_static_sconv(
    x: [*]f32,
    w_bf16: *const anyopaque,
    state: [*]f32,
    state_hist: ?[*]f32,
    hist_stride_f32: usize,
    c: i32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_static_sconv_ablate_res(
    res_x: [*]f32,
    y_in: [*]f32,
    block_dst: ?[*]f32,
    w_bf16: *const anyopaque,
    state: [*]f32,
    state_hist: ?[*]f32,
    hist_stride_f32: usize,
    abl_dir: ?[*]const f32,
    abl_det: ?[*]const f32,
    abl_w: f32,
    abl_off: f32,
    abl_thresh: f32,
    is_boundary: i32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_dynamic_sconv(
    x: [*]f32,
    sw_bf16: *const anyopaque,
    dyn_w: [*]const f32,
    state: [*]f32,
    state_hist: ?[*]f32,
    hist_stride_f32: usize,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_prep_qkr_store_kv(
    q: [*]f32,
    q_scale: *const anyopaque,
    r_in: [*]const f32,
    r_scale: *const anyopaque,
    r_proj: *const anyopaque,
    rel_bias: [*]f32,
    k_in: [*]const f32,
    v_in: [*]const f32,
    k_cache: *anyopaque,
    v_cache: *anyopaque,
    k_scale: ?*anyopaque,
    v_scale: ?*anyopaque,
    kv_fmt: i32,
    kv_cap: i32,
    is_global: i32,
    batch_size: i32,
    d_pos: *const i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_attn_forward(
    q: [*]const f32,
    gate: [*]const f32,
    rel_bias: [*]const f32,
    sink: [*]const f32,
    k_cache: *const anyopaque,
    v_cache: *const anyopaque,
    k_scale: ?*const anyopaque,
    v_scale: ?*const anyopaque,
    kv_fmt: i32,
    is_global: i32,
    split_buf: [*]f32,
    out_h: *anyopaque,
    batch_size: i32,
    d_pos: *const i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_moe_router(
    x_h: *const anyopaque,
    gate_w: *const anyopaque,
    gate_bias: [*]const f32,
    router_logits: [*]f32,
    topk_ids: [*]i32,
    topk_weights: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_moe_nvfp4(
    w13_data: *const anyopaque,
    w13_scales: [*]const u8,
    w13_factors: [*]const f32,
    w2_data: *const anyopaque,
    w2_scales: [*]const u8,
    w2_factors: [*]const f32,
    x_h: *const anyopaque,
    topk_ids: [*]const i32,
    topk_weights: [*]const f32,
    inter_h: *anyopaque,
    exp_offsets: [*]i32,
    sorted_pairs: [*]i32,
    y_out: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_moe_mxfp8(
    w13_data: *const anyopaque,
    w13_scales: [*]const u8,
    w2_data: *const anyopaque,
    w2_scales: [*]const u8,
    x_h: *const anyopaque,
    topk_ids: [*]const i32,
    topk_weights: [*]const f32,
    inter_h: *anyopaque,
    exp_offsets: [*]i32,
    sorted_pairs: [*]i32,
    y_out: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_ablate_and_res(
    res_src: [*]const f32,
    y_in: [*]const f32,
    dst: [*]f32,
    block_dst: ?[*]f32,
    abl_dir: ?[*]const f32,
    abl_det: ?[*]const f32,
    abl_w: f32,
    abl_off: f32,
    abl_thresh: f32,
    is_boundary: i32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_lm_head_sample(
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
pub extern "c" fn ink2_lm_head_verify_stoch(
    unembed: *const CLinearWeight,
    x_h: *const anyopaque,
    target_logits: [*]f32,
    scratch_val: [*]f32,
    scratch_idx: [*]i32,
    draft_tokens: [*]const i32,
    draft_probs: ?[*]const f32,
    draft_q_sel: ?[*]const f32,
    inv_draft_lut: ?[*]const i32,
    d_draft_is_delta: *const i32,
    vd: i32,
    batch_size: i32,
    sample_cfg: *const CSampleConfig,
    d_pos: *i32,
    out_accepted: [*]i32,
    out_num_accepted: *i32,
    d_next_anchor: *i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_copy_taps(
    src: [*]const f32,
    taps: [*]f32,
    slot: i32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_split_dspark_rnn(
    full_w: *const anyopaque,
    w_sp: *anyopaque,
    w_h: *anyopaque,
    w_f: *anyopaque,
) void;
pub extern "c" fn ink2_compute_dspark_fold(
    unembed_sub_bf16: *const anyopaque,
    hidden_out_w_bf16: *const anyopaque,
    hidden_out_b_bf16: *const anyopaque,
    out_fold_b: [*]f32,
    out_fold_w_bf16: *anyopaque,
    vd: i32,
) void;
pub extern "c" fn ink2_dspark_commit(
    dw: *const CInk2DsparkWeights,
    taps: [*]const f32,
    ctx_k: [*]?*anyopaque,
    ctx_v: [*]?*anyopaque,
    ctx_ks: [*]?*anyopaque,
    ctx_vs: [*]?*anyopaque,
    ctx_cap: [*]const i32,
    global_kv_fmt: i32,
    f_ring: [*]f32,
    scratch_mix_h: *anyopaque,
    scratch_kv: [*]f32,
    batch_size: i32,
    d_pos: *const i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_dspark_draft(
    embed: *const anyopaque,
    embed_norm: *const anyopaque,
    dw: *const CInk2DsparkWeights,
    d_anchor: *const i32,
    d_pos: *const i32,
    num_drafts: i32,
    ctx_k: [*]?*anyopaque,
    ctx_v: [*]?*anyopaque,
    ctx_ks: [*]?*anyopaque,
    ctx_vs: [*]?*anyopaque,
    ctx_cap: [*]const i32,
    global_kv_fmt: i32,
    split_buf: [*]f32,
    f_ring: [*]const f32,
    ws: [*]f32,
    out_drafts: [*]i32,
    out_conf: ?[*]f32,
    sample_cfg: ?*const CSampleConfig,
    out_draft_probs: ?[*]f32,
    out_draft_q_sel: ?[*]f32,
    out_draft_is_delta: ?*i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_assemble_verify_tokens(
    d_anchor: *const i32,
    d_drafts: [*]const i32,
    d_tokens: [*]i32,
    num_drafts: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn ink2_spec_verify_greedy(
    target_preds: [*]const i32,
    draft_tokens: [*]const i32,
    batch_size: i32,
    out_accepted: [*]i32,
    out_num_accepted: *i32,
    d_pos: *i32,
    d_next_anchor: *i32,
    stream: ?*anyopaque,
) void;

// --- Inkling-2-Mini 23L ViT Vision Encoder ---
pub const CInk2VisBlock = extern struct {
    ln1_w: ?*const anyopaque = null,
    ln1_b: ?*const anyopaque = null,
    q_w: ?*const anyopaque = null,
    q_b: ?*const anyopaque = null,
    k_w: ?*const anyopaque = null,
    k_b: ?*const anyopaque = null,
    v_w: ?*const anyopaque = null,
    v_b: ?*const anyopaque = null,
    out_w: ?*const anyopaque = null,
    out_b: ?*const anyopaque = null,
    ls1_g: ?*const anyopaque = null,
    ln2_w: ?*const anyopaque = null,
    ln2_b: ?*const anyopaque = null,
    fc1_w: ?*const anyopaque = null,
    fc1_b: ?*const anyopaque = null,
    fc2_w: ?*const anyopaque = null,
    fc2_b: ?*const anyopaque = null,
    ls2_g: ?*const anyopaque = null,
};

pub const CInk2VisWeights = extern struct {
    class_emb: ?*const anyopaque = null,
    cls_pos_emb: ?*const anyopaque = null,
    patch_w: ?*const anyopaque = null,
    pos_emb: ?*const anyopaque = null,
    ln_pre_w: ?*const anyopaque = null,
    ln_pre_b: ?*const anyopaque = null,
    blocks: [23]CInk2VisBlock = @splat(.{}),
    proj_in_w: ?*const anyopaque = null,
    proj_out_w: ?*const anyopaque = null,
};

pub const CInk2VisScratch = extern struct {
    patches_bf16: ?*anyopaque = null,
    hidden_f32: ?[*]f32 = null,
    norm_bf16: ?*anyopaque = null,
    q_f32: ?[*]f32 = null,
    k_f32: ?[*]f32 = null,
    v_f32: ?[*]f32 = null,
    attn_bf16: ?*anyopaque = null,
    mlp_f32: ?[*]f32 = null,
    mlp_bf16: ?*anyopaque = null,
    out_f32: ?[*]f32 = null,
};

pub extern "c" fn ink2_vision_encode_image(
    w: *const CInk2VisWeights,
    sc: *const CInk2VisScratch,
    h_p: i32,
    w_p: i32,
    stream: ?*anyopaque,
) void;

// --- KRAFTON/Raon-1-mini (Raon1MiniForCausalLM) Blackwell Kernels ---
pub extern "c" fn raon1_embed_init_streams(
    embed: *const anyopaque,
    tokens: [*]const i32,
    stream_buf: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_final_mean_norm_f16(
    stream_buf: [*]const f32,
    norm_w: *const anyopaque,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_mhc_route_agg_norm_f16(
    stream_buf: [*]const f32,
    phi_cat: *const anyopaque,
    params: [*]const f32,
    norm_w: *const anyopaque,
    scratch_z_inv: [*]f32,
    h_post_out: [*]f32,
    h_res_out: [*]f32,
    branch_in_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_mhc_mix_ablate(
    stream_buf: [*]f32,
    branch_out: [*]const f32,
    h_post: [*]const f32,
    h_res: [*]const f32,
    steer_vec: ?[*]const f32,
    steer_alpha_ptr: ?*const f32,
    abl_dir: ?[*]const f32,
    abl_det: ?[*]const f32,
    abl_w: f32,
    abl_off: f32,
    abl_thresh: f32,
    dump_last: ?[*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_linear_h(
    w: *const CLinearWeight,
    x_h: *const anyopaque,
    y: [*]f32,
    bf16_scratch: *anyopaque,
    w_bf16_scratch: ?*anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_bf16_linear_h(
    w: *const anyopaque,
    x_h: *const anyopaque,
    y: [*]f32,
    bf16_scratch: *anyopaque,
    n: i32,
    k: i32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_f32_to_f16(
    src: [*]const f32,
    dst_h: *anyopaque,
    n: usize,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_rda_in_projs_fp8_b1(
    wq: *const CLinearWeight,
    wk: *const CLinearWeight,
    wv: *const CLinearWeight,
    wg: *const CLinearWeight,
    wfa: *const anyopaque,
    wb: *const anyopaque,
    wrw: *const anyopaque,
    x_h: *const anyopaque,
    out_q: [*]f32,
    out_k: [*]f32,
    out_v: [*]f32,
    out_g: [*]f32,
    out_fa_h: *anyopaque,
    out_b: [*]f32,
    out_rw: [*]f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_mla_in_projs_fp8_b1(
    wg: *const CLinearWeight,
    wqa: *const anyopaque,
    wkva: *const anyopaque,
    x_h: *const anyopaque,
    out_g: [*]f32,
    out_qa: [*]f32,
    out_kva: [*]f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_fused_gate_up_situ_router_fp8_b1(
    wg: *const CLinearWeight,
    wu: *const CLinearWeight,
    w_router: ?*const anyopaque,
    gate_bias: ?[*]const f32,
    x_h: *const anyopaque,
    act_h: *anyopaque,
    router_logits: ?[*]f32,
    topk_ids: ?[*]i32,
    topk_weights: ?[*]f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_moe_mxfp8_b1_fused_shared(
    w13_data: *const anyopaque,
    w13_scales: [*]const u8,
    w2_data: *const anyopaque,
    w2_scales: [*]const u8,
    sh_down: *const CLinearWeight,
    sh_act_h: *const anyopaque,
    x_h: *const anyopaque,
    topk_ids: [*]const i32,
    topk_weights: [*]const f32,
    inter_h: *anyopaque,
    y_out: [*]f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_fused_gate_up_situ_router_nvfp4_b1(
    wg: *const CLinearWeight,
    wu: *const CLinearWeight,
    w_router: ?*const anyopaque,
    gate_bias: ?[*]const f32,
    x_h: *const anyopaque,
    act_h: *anyopaque,
    router_logits: ?[*]f32,
    topk_ids: ?[*]i32,
    topk_weights: ?[*]f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_moe_nvfp4_b1_fused_shared(
    w13_data: *const anyopaque,
    w13_scales: [*]const u8,
    w13_gscales: [*]const f32,
    w2_data: *const anyopaque,
    w2_scales: [*]const u8,
    w2_gscales: [*]const f32,
    sh_down: *const CLinearWeight,
    sh_act_h: *const anyopaque,
    x_h: *const anyopaque,
    topk_ids: [*]const i32,
    topk_weights: [*]const f32,
    inter_h: *anyopaque,
    y_out: [*]f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_rda_conv1d_silu(
    q: [*]f32,
    k: [*]f32,
    v: [*]f32,
    qw: [*]const f32,
    kw: [*]const f32,
    vw: [*]const f32,
    conv_state: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_rda_recurrent(
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    decay_raw: [*]const f32,
    beta_raw: [*]const f32,
    rda_delta: [*]const f32,
    a_log: [*]const f32,
    dt_bias: [*]const f32,
    state: [*]f32,
    out: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_rda_o_norm_gate_f16(
    o_in: [*]const f32,
    g_in: [*]const f32,
    norm_w: *const anyopaque,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_rda_replay_all18(
    hist_qkv: [*]f32,
    hist_decay: [*]const f32,
    hist_beta: [*]const f32,
    hist_delta: [*]const f32,
    qw_ptrs: *const anyopaque,
    kw_ptrs: *const anyopaque,
    vw_ptrs: *const anyopaque,
    alog_ptrs: *const anyopaque,
    dt_ptrs: *const anyopaque,
    snap_conv: [*]const f32,
    live_conv: [*]f32,
    conv_stride_f32: usize,
    snap_rec: [*]const f32,
    live_rec: [*]f32,
    rec_stride_f32: usize,
    keep_count: i32,
    hist_stride_b: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_mla_q_norm_f16(
    q_lat: [*]const f32,
    norm_w: *const anyopaque,
    out_h: *anyopaque,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_mla_kv_norm_store(
    kv_full: [*]const f32,
    norm_w: *const anyopaque,
    kv_cache: *anyopaque,
    kv_scale: ?[*]f32,
    kv_fmt: i32,
    kv_cap: i32,
    batch_size: i32,
    d_pos: *const i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_mla_absorbed_attn_gate_f16(
    q_full: [*]const f32,
    w_uk_t: *const anyopaque,
    w_uv: *const anyopaque,
    gate_in: [*]const f32,
    kv_cache: *const anyopaque,
    kv_scale: ?[*]const f32,
    kv_fmt: i32,
    q_abs_buf: [*]f32,
    split_buf: [*]f32,
    o_lat_buf: [*]f32,
    out_h: *anyopaque,
    batch_size: i32,
    d_pos: *const i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_situ_glu_f16(
    gate: [*]const f32,
    up: [*]const f32,
    out_h: *anyopaque,
    n: usize,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_moe_router(
    x_h: *const anyopaque,
    gate_w: *const anyopaque,
    gate_bias: [*]const f32,
    router_logits: [*]f32,
    topk_ids: [*]i32,
    topk_weights: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_moe_mxfp8(
    w13_data: *const anyopaque,
    w13_scales: [*]const u8,
    w2_data: *const anyopaque,
    w2_scales: [*]const u8,
    x_h: *const anyopaque,
    topk_ids: [*]const i32,
    topk_weights: [*]const f32,
    inter_h: *anyopaque,
    exp_offsets: [*]i32,
    sorted_pairs: [*]i32,
    shared_out: [*]const f32,
    y_out: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_moe_nvfp4(
    w13_data: *const anyopaque,
    w13_scales: [*]const u8,
    w13_gscales: [*]const f32,
    w2_data: *const anyopaque,
    w2_scales: [*]const u8,
    w2_gscales: [*]const f32,
    x_h: *const anyopaque,
    topk_ids: [*]const i32,
    topk_weights: [*]const f32,
    inter_h: *anyopaque,
    exp_offsets: [*]i32,
    sorted_pairs: [*]i32,
    shared_out: [*]const f32,
    y_out: [*]f32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_mark_seen_tokens(
    seen_mask: [*]u8,
    toks: [*]const i32,
    count: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn raon1_lm_head_sample(
    unembed: *const CLinearWeight,
    x_h: *const anyopaque,
    seen_mask: ?[*]u8,
    pres_pen_ptr: ?*const f32,
    out_tokens: [*]i32,
    out_logits: ?[*]f32,
    scratch_val: [*]f32,
    scratch_idx: [*]i32,
    sample_cfg: ?*const CSampleConfig,
    d_pos: *const i32,
    batch_size: i32,
    stream: ?*anyopaque,
) void;

// --- Unified DFlash2 Block-Diffusion Drafter Kernels ---
pub extern "c" fn dflash2_capture_feat_f16(
    src_f32: [*]const f32,
    dst_h: *anyopaque,
    B: i32,
    n_slots: i32,
    slot_idx: i32,
    feat_dim: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn dflash2_embed_noise(
    embed_bf16: *const anyopaque,
    d_anchor: *const i32,
    mask_token_id: i32,
    mask_embed_bf16: ?*const anyopaque, // M4-B: optional GPU-resident mask-token row [H] (null = read from embed table)
    out_f32: [*]f32,
    H: i32,
    B_noise: i32,
    scale: f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn dflash2_rmsnorm(
    x: [*]const f32,
    w_bf16: *const anyopaque,
    out_f32: ?[*]f32,
    out_h: ?*anyopaque,
    H: i32,
    B: i32,
    eps: f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn dflash2_bf16_linear_h(
    w_bf16: *const anyopaque,
    x_h: *const anyopaque,
    y: [*]f32,
    N: i32,
    K: i32,
    B: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn dflash2_grouped_dyn_conv(
    in_f32: [*]const f32,
    dyn_f32: [*]const f32,
    base_bf16: *const anyopaque,
    res_f32: ?[*]f32,
    out_h: ?*anyopaque,
    H: i32,
    B: i32,
    side: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn dflash2_ctx_kv_store(
    k_in: [*]const f32,
    v_in: [*]const f32,
    k_norm_w: *const anyopaque,
    k_ring: *anyopaque,
    v_ring: *anyopaque,
    NKV: i32,
    N_ctx: i32,
    base_pos: i32,
    d_pos: ?*const i32,
    eps: f32,
    rope_theta: f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn dflash2_noise_qkv_prep(
    q_in: [*]const f32,
    k_in: [*]const f32,
    v_in: [*]const f32,
    q_norm_w: *const anyopaque,
    k_norm_w: *const anyopaque,
    q_out: [*]f32,
    k_noise: *anyopaque,
    v_noise: *anyopaque,
    NH: i32,
    NKV: i32,
    B_noise: i32,
    d_pos: *const i32,
    eps: f32,
    rope_theta: f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn dflash2_swa_attn(
    q_in: [*]const f32,
    k_ring: *const anyopaque,
    v_ring: *const anyopaque,
    k_noise: *const anyopaque,
    v_noise: *const anyopaque,
    out_h: *anyopaque,
    NH: i32,
    NKV: i32,
    B_noise: i32,
    d_pos: *const i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn dflash2_swiglu_f16(
    gate: [*]const f32,
    up: [*]const f32,
    out_h: *anyopaque,
    n: usize,
    stream: ?*anyopaque,
) void;
pub extern "c" fn dflash2_select_candidates(
    logits: [*]const f32,
    proj_h: [*]const f32,
    pred_cb: *const anyopaque,
    succ_cb: *const anyopaque,
    d_anchor: *const i32,
    stage1_val: [*]f32,
    stage1_idx: [*]i32,
    d_drafts: [*]i32,
    V_valid: i32,
    V_stride: i32,
    n_draft: i32,
    pre_softcap: f32,
    post_softcap: f32,
    stream: ?*anyopaque,
) void;
