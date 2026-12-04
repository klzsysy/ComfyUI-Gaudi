// Fused Q-RMSNorm + K-RMSNorm + full-128 split-half RoPE with on-device pos_i32 table lookup.
// Designed for Qwen3-VL / Qwen3 GQA decode (head_dim == 128, full rotary).
// Inputs:
//   q_in    : [num_heads * 128, rows] BF16
//   k_in    : [num_kv_heads * 128, rows] BF16
//   qn_w    : [128] BF16
//   kn_w    : [128] BF16
//   rot_tab : [128, max_pos] FP32 ([0..63] = cos[0..63], [64..127] = sin[0..63])
//   pos_i32 : [1] int32 (base position index into rot_tab; row r uses base_pos + r)
// Outputs:
//   xq_out  : [128, rows, num_heads, 1] BF16
//   xk_out  : [128, rows, num_kv_heads, 1] BF16
static inline float64 ld_bf16_linear_f32(int5 pos, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(pos, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

void main(tensor q_in, tensor k_in, tensor qn_w, tensor kn_w, tensor rot_tab, tensor pos_i32,
          tensor xq_out, tensor xk_out,
          int num_heads, int num_kv_heads, int rows, int add_one, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_heads = num_heads + num_kv_heads;
    const float inv_128 = 1.0f / 128.0f;
    const int base_pos = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos_i32));

    for (int wid = begin[0]; wid < end[0] && wid < total_heads; ++wid) {
        const int is_q = (wid < num_heads);
        const int h = is_q ? wid : (wid - num_heads);
        const int src_col = h * 128;

        float64 wf0 = ld_bf16_linear_f32((int5){0, 0, 0, 0, 0}, is_q ? qn_w : kn_w);
        float64 wf1 = ld_bf16_linear_f32((int5){64, 0, 0, 0, 0}, is_q ? qn_w : kn_w);
        if (add_one) {
            wf0 = wf0 + 1.0f;
            wf1 = wf1 + 1.0f;
        }

        for (int r = 0; r < rows; ++r) {
            float64 x0 = ld_bf16_linear_f32((int5){src_col, r, 0, 0, 0}, is_q ? q_in : k_in);
            float64 x1 = ld_bf16_linear_f32((int5){src_col + 64, r, 0, 0, 0}, is_q ? q_in : k_in);

            float64 ss = v_f32_reduce_nolut_add(x0 * x0 + x1 * x1);
            float64 rstd = rsqrt_f32(ss * inv_128 + eps);

            float64 n0 = x0 * rstd * wf0;
            float64 n1 = x1 * rstd * wf1;

            const int p_row = base_pos + r;
            float64 cos64 = v_f32_ld_tnsr_b((int5){0, p_row, 0, 0, 0}, rot_tab);
            float64 sin64 = v_f32_ld_tnsr_b((int5){64, p_row, 0, 0, 0}, rot_tab);

            float64 r0 = n0 * cos64 - n1 * sin64;
            float64 r1 = n1 * cos64 + n0 * sin64;
            bfloat128 out128 = v_convert_f32_to_bf16_all_b(
                (float128){r0, r1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);

            if (is_q) {
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, xq_out, out128);
            } else {
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, xk_out, out128);
            }
        }
    }
}
