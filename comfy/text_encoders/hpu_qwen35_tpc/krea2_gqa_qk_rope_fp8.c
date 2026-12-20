// Fused Krea2 GQA Q/K zero-centered (1+scale) FP32 RMSNorm + Pairwise RoPE + q_scale + optional pad + HND layout.
// Row-major index space (loads pe_cs[r] once per row across all Q+K heads) with hardware LUT rsqrt_f32.
// 0 B VLM, 0 VRF spills.
//
// Inputs:
//   q_raw  : [heads*128, L] BF16
//   k_raw  : [kvheads*128, L] BF16
//   qn_w   : [128] BF16 (zero-centered qnorm.scale)
//   kn_w   : [128] BF16 (zero-centered knorm.scale)
//   pe_cs  : [128, L] FP32 (0..63 = cos64, 64..127 = sin64)
// Outputs:
//   qh_out : [128, L, heads] BF16
//   kh_out : [128, k_pad, kvheads] BF16  (k_pad = ((L + pad_align - 1) / pad_align) * pad_align)

void main(tensor q_raw, tensor k_raw, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor qh_out, tensor kh_out,
          int L, int k_pad, int heads, int kvheads, float eps, float q_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < L) ? end[0] : L;
    if (r0 >= r1) return;

    const float inv_128 = 1.0f / 128.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();

    float128 qwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, qn_w), 0, (float128){0}, 1, 0);
    float128 kwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kn_w), 0, (float128){0}, 1, 0);
    float64 qw0 = (qwf.v1 + 1.0f) * q_scale;
    float64 qw1 = (qwf.v2 + 1.0f) * q_scale;
    float64 kw0 = kwf.v1 + 1.0f;
    float64 kw1 = kwf.v2 + 1.0f;

    for (int r = r0; r < r1; ++r) {
        float64 c0 = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
        float64 s0 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);

        int h = 0;
        for (; h + 1 < heads; h += 2) {
            float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){h * 128, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(h + 1) * 128, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float64 rs0 = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(x0.v1 * x0.v1 + x0.v2 * x0.v2, m32) * inv_128 + eps);
            float64 rs1 = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(x1.v1 * x1.v1 + x1.v2 * x1.v2, m32) * inv_128 + eps);
            float64 e0 = x0.v1 * rs0 * qw0, o0 = x0.v2 * rs0 * qw1;
            float64 e1 = x1.v1 * rs1 * qw0, o1 = x1.v2 * rs1 * qw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){e0 * c0 - o0 * s0, o0 * c0 + e0 * s0}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r, h + 1, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){e1 * c0 - o1 * s0, o1 * c0 + e1 * s0}, SW_RHNE, zero_bf, 1, 0));
        }
        if (h < heads) {
            float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){h * 128, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float64 rs0 = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(x0.v1 * x0.v1 + x0.v2 * x0.v2, m32) * inv_128 + eps);
            float64 e0 = x0.v1 * rs0 * qw0, o0 = x0.v2 * rs0 * qw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){e0 * c0 - o0 * s0, o0 * c0 + e0 * s0}, SW_RHNE, zero_bf, 1, 0));
        }

        h = 0;
        for (; h + 1 < kvheads; h += 2) {
            float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){h * 128, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(h + 1) * 128, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float64 rs0 = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(x0.v1 * x0.v1 + x0.v2 * x0.v2, m32) * inv_128 + eps);
            float64 rs1 = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(x1.v1 * x1.v1 + x1.v2 * x1.v2, m32) * inv_128 + eps);
            float64 e0 = x0.v1 * rs0 * kw0, o0 = x0.v2 * rs0 * kw1;
            float64 e1 = x1.v1 * rs1 * kw0, o1 = x1.v2 * rs1 * kw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){e0 * c0 - o0 * s0, o0 * c0 + e0 * s0}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r, h + 1, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){e1 * c0 - o1 * s0, o1 * c0 + e1 * s0}, SW_RHNE, zero_bf, 1, 0));
        }
        if (h < kvheads) {
            float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){h * 128, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float64 rs0 = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(x0.v1 * x0.v1 + x0.v2 * x0.v2, m32) * inv_128 + eps);
            float64 e0 = x0.v1 * rs0 * kw0, o0 = x0.v2 * rs0 * kw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){e0 * c0 - o0 * s0, o0 * c0 + e0 * s0}, SW_RHNE, zero_bf, 1, 0));
        }
    }

    const int pad_len = k_pad - L;
    if (pad_len > 0) {
        if (L >= pad_len) {
            int pr0 = L - pad_len;
            if (r0 > pr0) pr0 = r0;
            for (int pr = pr0; pr < r1; ++pr) {
                const int z = pr + pad_len;
                for (int h = 0; h < kvheads; ++h) {
                    v_bf16_st_tnsr((int5){0, z, h, 0, 0}, kh_out, zero_bf);
                }
            }
        } else if (r0 == 0) {
            for (int z = L; z < k_pad; ++z) {
                for (int h = 0; h < kvheads; ++h) {
                    v_bf16_st_tnsr((int5){0, z, h, 0, 0}, kh_out, zero_bf);
                }
            }
        }
    }
}
