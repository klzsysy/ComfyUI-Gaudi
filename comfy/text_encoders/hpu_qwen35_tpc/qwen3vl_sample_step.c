// Single-core branchless post-TopK sampling (temperature, min_p, top_p, softmax, CDF) + pos_i32 increment.
// Supports k <= 64, single row (M=1). Zero VLM.
static inline float64 bcast_f32_0(float64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    float64 g = v_f32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 0, 0, writes, 0);
    return v_f32_shuffle_b(g, (unsigned char)128, 0, 0);
}

static inline int64 bcast_i32_0(int64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    int64 g = v_i32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 0, 0, writes, 0);
    return v_i32_shuffle_b(g, (unsigned char)128, 0, 0);
}

static inline int64 pick_lane_i32(int64 vec, int64 lane_i, int64 idx_bcast) {
    bool64 m = v_i32_cmp_eq_b(lane_i, idx_bcast, 0, (bool64){0}, 1, 0);
    return bcast_i32_0(v_i32_reduce_nolut_add(v_i32_mov_vb(vec, 0, 0, m, 0)));
}

void main(tensor top_vals, tensor top_idx, tensor rand_u, tensor pos_in,
          tensor tok_out, tensor pos_out,
          int k, int do_sample, float inv_temp, float top_p, float min_p) {
    const int5 begin = get_index_space_offset();
    if (begin[0] != 0) return;

    const int64 lane_i = (int64)read_lane_id_4b_b();
    const bool64 valid_k = v_i32_cmp_less_b(lane_i, k, 0, (bool64){0}, 1, 0);
    const bool64 lane_eq_0 = v_i32_cmp_eq_b(lane_i, 0, 0, (bool64){0}, 1, 0);

    int64 tok_bcast;
    if (!do_sample || k <= 1) {
        int t0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, top_idx));
        tok_bcast = (int64)t0;
    } else {
        float64 v_vec = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, top_vals) * inv_temp;
        int64 idx_vec = v_i32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, top_idx);
        float64 v0 = bcast_f32_0(v_vec);
        bool64 valid = valid_k;
        float64 e_vec = v_f32_mov_vb(exp_f32(v_vec - v0), 0, 0.0f, valid, 0);
        float64 p_vec = e_vec * ((float64)1.0f / v_f32_reduce_nolut_add(e_vec));

        if (min_p > 0.0f) {
            float64 p0 = bcast_f32_0(p_vec);
            bool64 keep_m = v_f32_cmp_geq_b(p_vec, p0 * min_p, 0, (bool64){0}, 1, 0);
            valid = to_bool64(v_i1_and_b(from_bool64(valid), from_bool64(keep_m), 0, (bool256){0}, 1, 0));
            e_vec = v_f32_mov_vb(e_vec, 0, 0.0f, valid, 0);
            p_vec = e_vec * ((float64)1.0f / v_f32_reduce_nolut_add(e_vec));
        }
        if (top_p < 1.0f) {
            float64 prev_cum = 0.0f;
            for (int j = 1; j < k; ++j) {
                bool64 lt_j = v_i32_cmp_less_b(lane_i, j, 0, (bool64){0}, 1, 0);
                float64 s = v_f32_reduce_nolut_add(v_f32_mov_vb(p_vec, 0, 0.0f, lt_j, 0));
                bool64 eq_j = v_i32_cmp_eq_b(lane_i, j, 0, (bool64){0}, 1, 0);
                prev_cum = v_f32_mov_vb(s, 0, prev_cum, eq_j, 0);
            }
            bool64 keep_p = v_f32_cmp_less_b(prev_cum, top_p, 0, (bool64){0}, 1, 0);
            keep_p = to_bool64(v_i1_or_b(from_bool64(keep_p), from_bool64(lane_eq_0), 0, (bool256){0}, 1, 0));
            valid = to_bool64(v_i1_and_b(from_bool64(valid), from_bool64(keep_p), 0, (bool256){0}, 1, 0));
            e_vec = v_f32_mov_vb(e_vec, 0, 0.0f, valid, 0);
            p_vec = e_vec * ((float64)1.0f / v_f32_reduce_nolut_add(e_vec));
        }

        float u_s = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, rand_u));
        float64 cdf = (float64)2.0f;
        for (int j = 0; j < k; ++j) {
            bool64 le_j = v_i32_cmp_leq_b(lane_i, j, 0, (bool64){0}, 1, 0);
            float64 s = v_f32_reduce_nolut_add(v_f32_mov_vb(p_vec, 0, 0.0f, le_j, 0));
            bool64 eq_j = v_i32_cmp_eq_b(lane_i, j, 0, (bool64){0}, 1, 0);
            cdf = v_f32_mov_vb(s, 0, cdf, eq_j, 0);
        }
        bool64 le_u = v_f32_cmp_leq_b(cdf, (float64)u_s, 0, (bool64){0}, 1, 0);
        int64 cnt = bcast_i32_0(v_i32_reduce_nolut_add(v_i32_mov_vb(1, 0, 0, le_u, 0)));
        cnt = v_i32_min_b(cnt, k - 1, 0, cnt, 1, 0);
        tok_bcast = pick_lane_i32(idx_vec, lane_i, cnt);
    }

    int cur_pos = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos_in));
    int64 next_pos = (int64)(cur_pos + 1);

    v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, tok_out, tok_bcast);
    v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, pos_out, next_pos);
}
