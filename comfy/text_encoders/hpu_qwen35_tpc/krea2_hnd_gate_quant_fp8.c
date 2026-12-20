// Fused Krea2 GQA attention output scaling (v_scale[h/gqa] / row_sum) + HND->NHD transpose
// + * sigmoid(gate) + per-row dynamic FP8 E4M3 quantization for attn.wo.
// Uses hardware tanh_bf16 (sigmoid(x) = 0.5 * (1 + tanh(0.5 * x))) and 8-row vectorized eff_vlm.
// Supports has_sum == 1 (RMW expmax path) and has_sum == 0 (FusedSDPA path).
// VLM: 48*256B (row0_vlm) + 12*256B (eff_vlm) = 15 KiB <= 16 KiB small VLM (LUT-safe).
//
// Inputs:
//   attn_in     : [128, rows, heads] BF16
//   gate        : [heads*128, rows] BF16
//   head_scales : [64, kvheads] FP32 (element [0, kh] = v_scale[kh], ignored when has_sum == 0)
//   sum_in      : [stat_stride, heads] FP32 (stat_stride >= rows, ignored when has_sum == 0)
// Outputs:
//   out_q       : [heads*128, rows] FP8 E4M3
//   out_scale   : [rows] FP32

__local__ bfloat128 row0_vlm[48];  // 12 KiB
__local__ float64 eff_vlm[12];     // 3 KiB  (total 15 KiB <= 16 KiB small VLM)

#define APPLY_KREA2_HEAD_SUM_BF16(H_IDX, DG_IDX)                                                           \
    do {                                                                                                   \
        float64 e0 = v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFF, DG_IDX, DG_IDX, DG_IDX, DG_IDX,            \
                                                SW_MDG_ALL, s0, 1, 0);                                     \
        bfloat128 hsb = v_convert_f32_to_bf16_all_b((float128){e0, e0}, SW_RHNE, zero_bf, 1, 0);           \
        bfloat128 gb = v_bf16_ld_tnsr_b((int5){(H_IDX) * 128, r, 0, 0, 0}, gate);                          \
        bfloat128 th = tanh_bf16(v_bf16_mul_b(gb, half_b, 0, gb, 1, 0));                                   \
        bfloat128 sg = v_bf16_mac_b(th, hsb, hsb, 0, 1, 0);                                                \
        bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, (H_IDX), 0, 0}, attn_in), sg, 0, sg, 1, 0); \
        row0_vlm[(H_IDX)] = v0;                                                                            \
        amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, amax0, 1, 0);                        \
    } while (0)

#define APPLY_KREA2_HEAD_NOSUM_BF16(H_IDX)                                                                 \
    do {                                                                                                   \
        bfloat128 gb = v_bf16_ld_tnsr_b((int5){(H_IDX) * 128, r, 0, 0, 0}, gate);                          \
        bfloat128 th = tanh_bf16(v_bf16_mul_b(gb, half_b, 0, gb, 1, 0));                                   \
        bfloat128 sg = v_bf16_mac_b(th, half_b, half_b, 0, 1, 0);                                          \
        bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, (H_IDX), 0, 0}, attn_in), sg, 0, sg, 1, 0); \
        row0_vlm[(H_IDX)] = v0;                                                                            \
        amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, amax0, 1, 0);                        \
    } while (0)

void main(tensor attn_in, tensor gate, tensor head_scales, tensor sum_in,
          tensor out_q, tensor out_scale, int rows, int heads, int kvheads, int has_sum) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const bfloat128 zero_bf = (bfloat128)0.0f;
    const bfloat half_b = (bfloat)0.5f;
    const float inv_240 = 1.0f / 240.0f;
    const int groups = heads >> 2;
    const int gqa = heads / kvheads;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int dg_all = SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    if (has_sum) {
        float vs_slm[48];
        for (int kh = 0; kh < kvheads; ++kh) {
            vs_slm[kh] = s_f32_ld_g(gen_addr((int5){0, kh, 0, 0, 0}, head_scales)) * 0.5f;
        }

        for (int r_blk = r0; r_blk < r1; r_blk += 8) {
            const int r_end = (r_blk + 8 < r1) ? (r_blk + 8) : r1;
            for (int g = 0; g < groups; ++g) {
                const int h0 = g << 2;
                const int kh0 = h0 / gqa;
                float64 hs = (float64)vs_slm[kh0];
                if (((h0 + 3) / gqa) != kh0) {
                    hs = v_f32_mov_dual_group_b((float64)vs_slm[(h0 + 1) / gqa],
                                                0xFFFFFFFF, 0, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, hs, 1, 0);
                    hs = v_f32_mov_dual_group_b((float64)vs_slm[(h0 + 2) / gqa],
                                                0xFFFFFFFF, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, hs, 1, 0);
                    hs = v_f32_mov_dual_group_b((float64)vs_slm[(h0 + 3) / gqa],
                                                0xFFFFFFFF, 0, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, hs, 1, 0);
                }
                float64 sm = v_f32_ld_tnsr_b((int5){r_blk, h0, 0, 0, 0}, sum_in);
                sm = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 1, 0, 0, 0}, sum_in),
                                            0xFFFFFFFF, 0, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, sm, 1, 0);
                sm = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 2, 0, 0, 0}, sum_in),
                                            0xFFFFFFFF, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, sm, 1, 0);
                sm = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 3, 0, 0, 0}, sum_in),
                                            0xFFFFFFFF, 0, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, sm, 1, 0);
                eff_vlm[g] = hs / v_f32_max_b(sm, 1e-12f, 0, sm, 1, 0);
            }

            for (int k = 0; r_blk + k < r_end; ++k) {
                const int r = r_blk + k;
                const uchar256 lut0 = (uchar256)(uint64)(0x80808080u + (unsigned)k * 0x01010101u);
                bfloat128 amax0 = zero_bf;
                for (int g = 0; g < groups; ++g) {
                    const int h0 = g << 2;
                    float64 ef = eff_vlm[g];
                    float64 s0 = v_f32_shuffle_b(ef, lut0, 0, ef, 1, 0);
                    s0 = v_f32_mov_group_b(s0, 0xFFFFFFFF, dg_all, s0, 1, 0);
                    APPLY_KREA2_HEAD_SUM_BF16(h0, 0);
                    APPLY_KREA2_HEAD_SUM_BF16(h0 + 1, 1);
                    APPLY_KREA2_HEAD_SUM_BF16(h0 + 2, 2);
                    APPLY_KREA2_HEAD_SUM_BF16(h0 + 3, 3);
                }
                float128 af0 = v_convert_bf16_to_f32_all_b(amax0, 0, (float128){0}, 1, 0);
                float64 sc0 = v_f32_max_b(
                    v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(af0.v1, af0.v2, 0, af0.v1, 1, 0), m32),
                    1e-12f, 0, af0.v1, 1, 0) * inv_240;
                v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc0, 0, 0);
                float64 is0 = (float64)1.0f / sc0;
                bfloat128 isb0 = v_convert_f32_to_bf16_all_b((float128){is0, is0}, SW_RHNE, zero_bf, 1, 0);
                for (int h = 0; h < heads; h += 2) {
                    bfloat128 a0 = v_bf16_mul_b(row0_vlm[h], isb0, 0, isb0, 1, 0);
                    bfloat128 a1 = v_bf16_mul_b(row0_vlm[h + 1], isb0, 0, isb0, 1, 0);
                    v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q,
                        v_convert_bf16_to_f8_all_b((bfloat256){a0, a1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
                }
            }
        }
    } else {
        for (int r = r0; r < r1; ++r) {
            bfloat128 amax0 = zero_bf;
            for (int h = 0; h < heads; h += 2) {
                APPLY_KREA2_HEAD_NOSUM_BF16(h);
                APPLY_KREA2_HEAD_NOSUM_BF16(h + 1);
            }
            float128 af0 = v_convert_bf16_to_f32_all_b(amax0, 0, (float128){0}, 1, 0);
            float64 sc0 = v_f32_max_b(
                v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(af0.v1, af0.v2, 0, af0.v1, 1, 0), m32),
                1e-12f, 0, af0.v1, 1, 0) * inv_240;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc0, 0, 0);
            float64 is0 = (float64)1.0f / sc0;
            bfloat128 isb0 = v_convert_f32_to_bf16_all_b((float128){is0, is0}, SW_RHNE, zero_bf, 1, 0);
            for (int h = 0; h < heads; h += 2) {
                bfloat128 a0 = v_bf16_mul_b(row0_vlm[h], isb0, 0, isb0, 1, 0);
                bfloat128 a1 = v_bf16_mul_b(row0_vlm[h + 1], isb0, 0, isb0, 1, 0);
                v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q,
                    v_convert_bf16_to_f8_all_b((bfloat256){a0, a1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            }
        }
    }
}
