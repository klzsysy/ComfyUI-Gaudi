#include <tpc_kernel_lib_interface.h>
#include <cstring>
#include <cstdint>
#include "params.h"

using namespace tpc_lib_api;

extern "C" const unsigned char topk_s1_start[], topk_s1_end[];
extern "C" const unsigned char topk_s2_start[], topk_s2_end[];
extern "C" const unsigned char topk_s3_start[], topk_s3_end[];
extern "C" const unsigned char gdn_rec_start[], gdn_rec_end[];
extern "C" const unsigned char gdn_conv_start[], gdn_conv_end[];
extern "C" const unsigned char rms_q_start[], rms_q_end[];
extern "C" const unsigned char gated_rms_q_start[], gated_rms_q_end[];
extern "C" const unsigned char sig_mul_q_start[], sig_mul_q_end[];
extern "C" const unsigned char silu_mul_s1_start[], silu_mul_s1_end[];
extern "C" const unsigned char silu_mul_s2_start[], silu_mul_s2_end[];
extern "C" const unsigned char qk_norm_rope_start[], qk_norm_rope_end[];
extern "C" const unsigned char sample_accept_start[], sample_accept_end[];
extern "C" const unsigned char dual_rms_cat_start[], dual_rms_cat_end[];
extern "C" const unsigned char moss_situ_q_start[], moss_situ_q_end[];
extern "C" const unsigned char moss_qkv_prep_start[], moss_qkv_prep_end[];
extern "C" const unsigned char moss_res_adaln_q_start[], moss_res_adaln_q_end[];
extern "C" const unsigned char moss_hnd_scale_q_start[], moss_hnd_scale_q_end[];
extern "C" const unsigned char moss_hnd_scale_sum_q_start[], moss_hnd_scale_sum_q_end[];
extern "C" const unsigned char moss_expmax_fp8_start[], moss_expmax_fp8_end[];
extern "C" const unsigned char qwen_expmax_bf16_start[], qwen_expmax_bf16_end[];
extern "C" const unsigned char qwen_expmax_fp8_start[], qwen_expmax_fp8_end[];
extern "C" const unsigned char qwen_qk_rope_fp8_start[], qwen_qk_rope_fp8_end[];
extern "C" const unsigned char qwen_v_quant_fp8_start[], qwen_v_quant_fp8_end[];
extern "C" const unsigned char qwen_hnd_scale_sum_q_start[], qwen_hnd_scale_sum_q_end[];
extern "C" const unsigned char qwen_res_adaln_q_start[], qwen_res_adaln_q_end[];
extern "C" const unsigned char vae_rmsnorm_silu_bf16_start[], vae_rmsnorm_silu_bf16_end[];
extern "C" const unsigned char vae_dupup2d_add_bf16_start[], vae_dupup2d_add_bf16_end[];
extern "C" const unsigned char qwen3vl_qk_norm_rope_start[], qwen3vl_qk_norm_rope_end[];
extern "C" const unsigned char qwen3vl_sample_step_start[], qwen3vl_sample_step_end[];
extern "C" const unsigned char krea2_res_adaln_q_start[], krea2_res_adaln_q_end[];
extern "C" const unsigned char krea2_gqa_qk_rope_fp8_start[], krea2_gqa_qk_rope_fp8_end[];
extern "C" const unsigned char krea2_gqa_v_quant_fp8_start[], krea2_gqa_v_quant_fp8_end[];
extern "C" const unsigned char krea2_hnd_gate_quant_fp8_start[], krea2_hnd_gate_quant_fp8_end[];

static const char* const kGuids[] = {
    "comfy_topk_s1_bmax",
    "comfy_topk_s2_blocks",
    "comfy_topk_s3_extract",
    "comfy_gdn_rec_f32",
    "comfy_gdn_conv_bf16",
    "comfy_rmsnorm_quant_fp8",
    "comfy_gated_rmsnorm_quant_fp8",
    "comfy_sig_mul_quant_fp8",
    "comfy_silu_mul_quant_s1",
    "comfy_silu_mul_quant_s2",
    "comfy_qk_norm_rope_bf16",
    "comfy_sample_tree_accept_i32",
    "comfy_dual_rmsnorm_cat_quant_fp8",
    "comfy_moss_situ_quant_fp8",
    "comfy_moss_qkv_prep_fp8",
    "comfy_moss_res_adaln_quant_fp8",
    "comfy_moss_hnd_scale_quant_fp8",
    "comfy_moss_hnd_scale_sum_quant_fp8",
    "comfy_moss_expmax_fp8",
    "comfy_qwen_expmax_bf16",
    "comfy_qwen_expmax_fp8",
    "comfy_qwen_qk_rope_fp8",
    "comfy_qwen_v_quant_fp8",
    "comfy_qwen_hnd_scale_sum_quant_fp8",
    "comfy_qwen_res_adaln_quant_fp8",
    "comfy_vae_rmsnorm_silu_bf16",
    "comfy_vae_dupup2d_add_bf16",
    "comfy_qwen3vl_qk_norm_rope_bf16",
    "comfy_qwen3vl_sample_step_i32",
    "comfy_krea2_res_adaln_quant_fp8",
    "comfy_krea2_gqa_qk_rope_fp8",
    "comfy_krea2_gqa_v_quant_fp8",
    "comfy_krea2_hnd_gate_quant_fp8",
};
static constexpr uint32_t kNumGuids = sizeof(kGuids) / sizeof(kGuids[0]);

static inline uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline int silu_chunks(int dim, int rows) {
    return (dim >= 6144) ? ((rows <= 2) ? 12 : 3) : 1;
}

static inline int silu_chunk_sz(int dim, int chunks) {
    return (((dim + chunks - 1) / chunks) + 255) & ~255;
}

static void set_all_required(HabanaKernelInstantiation* out, uint32_t nin, uint32_t nout) {
    out->auxiliaryTensorNr = 0;
    for (uint32_t i = 0; i < nin; ++i) {
        std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[i].allRequired = 1;
    }
    for (uint32_t i = 0; i < nout; ++i) {
        std::memset(&out->outputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->outputTensorAccessPattern[i].allRequired = 1;
        out->outputTensorAccessPattern[i].noRmwAccess = 1;
    }
}

static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = static_cast<uint32_t>(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize);
    return GLUE_SUCCESS;
}

extern "C" uint64_t GetLibVersion() { return 1; }

extern "C" GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const uint32_t cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? kNumGuids : 0;
    if (guids && cap >= kNumGuids && *count) {
        for (uint32_t i = 0; i < kNumGuids; ++i) {
            std::memset(&guids[i], 0, sizeof(GuidInfo));
            std::strcpy(guids[i].name, kGuids[i]);
        }
    }
    return GLUE_SUCCESS;
}

extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
    if (!std::strcmp(name, "comfy_topk_s1_bmax")) {
        const auto& lg = p->inputTensors[0]->geometry;
        auto& g = out->outputTensors[0]->geometry;
        g = lg;
        g.dataType = DATA_F32;
        g.maxSizes[0] = g.minSizes[0] = (lg.maxSizes[0] + 127) / 128;
        g.maxSizes[1] = g.minSizes[1] = lg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_topk_s2_blocks")) {
        const auto* prm = static_cast<const TopkS2Params*>(p->nodeParams.nodeParams);
        const auto& bm = p->inputTensors[0]->geometry;
        auto& g = out->outputTensors[0]->geometry;
        g = bm;
        g.dataType = DATA_I32;
        g.maxSizes[0] = g.minSizes[0] = static_cast<uint64_t>(prm->k);
        g.maxSizes[1] = g.minSizes[1] = bm.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_topk_s3_extract")) {
        const auto* prm = static_cast<const TopkS3Params*>(p->nodeParams.nodeParams);
        const auto& lg = p->inputTensors[0]->geometry;
        for (int o = 0; o < 2; ++o) {
            auto& g = out->outputTensors[o]->geometry;
            g = lg;
            g.dataType = (o == 0) ? DATA_F32 : DATA_I32;
            g.maxSizes[0] = g.minSizes[0] = static_cast<uint64_t>(prm->k);
            g.maxSizes[1] = g.minSizes[1] = lg.maxSizes[1];
        }
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_gdn_rec_f32")) {
        const auto* prm = static_cast<const GdnRecParams*>(p->nodeParams.nodeParams);
        const auto& st = p->inputTensors[0]->geometry;
        const auto& cc = p->inputTensors[2]->geometry;
        out->outputTensors[0]->geometry = st;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = cc;
        o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = static_cast<uint64_t>(prm->vh) * static_cast<uint64_t>(prm->v_hd);
        o1.maxSizes[1] = o1.minSizes[1] = cc.maxSizes[1];
        o1.maxSizes[2] = o1.minSizes[2] = cc.maxSizes[2];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_gdn_conv_bf16")) {
        out->outputTensors[0]->geometry = p->inputTensors[0]->geometry;
        out->outputTensors[1]->geometry = p->inputTensors[2]->geometry;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_rmsnorm_quant_fp8")) {
        const auto* prm = static_cast<const RmsQuantParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = xg;
        if (!prm->has_res) { o0.maxSizes[0] = o0.minSizes[0] = 1; o0.maxSizes[1] = o0.minSizes[1] = 1; }
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = xg;
        if (!prm->store_norm) { o1.maxSizes[0] = o1.minSizes[0] = 1; o1.maxSizes[1] = o1.minSizes[1] = 1; }
        auto& o2 = out->outputTensors[2]->geometry;
        o2 = xg; o2.dataType = DATA_F8_143;
        if (prm->store_norm == 2) { o2.maxSizes[0] = o2.minSizes[0] = 1; o2.maxSizes[1] = o2.minSizes[1] = 1; }
        auto& o3 = out->outputTensors[3]->geometry;
        o3 = xg; o3.dataType = DATA_F32; o3.maxSizes[0] = o3.minSizes[0] = 1;
        if (prm->store_norm == 2) { o3.maxSizes[1] = o3.minSizes[1] = 1; }
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_gated_rmsnorm_quant_fp8")) {
        const auto& zg = p->inputTensors[1]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = zg; o0.dataType = DATA_F8_143;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = zg; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = 1;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_sig_mul_quant_fp8")) {
        const auto& xg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = xg; o0.dataType = DATA_F8_143;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = xg; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = 1;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_silu_mul_quant_s1")) {
        const auto& gg = p->inputTensors[0]->geometry;
        int dim = int(gg.maxSizes[0]);
        int rows = int(gg.maxSizes[1]);
        int ch = silu_chunks(dim, rows);
        out->outputTensors[0]->geometry = gg;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 3;
        o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = 64;
        o1.maxSizes[1] = o1.minSizes[1] = static_cast<uint64_t>(ch);
        o1.maxSizes[2] = o1.minSizes[2] = static_cast<uint64_t>(rows);
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_silu_mul_quant_s2")) {
        const auto& yg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = yg; o0.dataType = DATA_F8_143;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = yg; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = 1;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_qk_norm_rope_bf16")) {
        const auto* prm = static_cast<const QkNormRopeParams*>(p->nodeParams.nodeParams);
        const auto& qgg = p->inputTensors[0]->geometry;
        uint64_t rows = qgg.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 4; o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = 256;
        o0.maxSizes[1] = o0.minSizes[1] = rows;
        o0.maxSizes[2] = o0.minSizes[2] = static_cast<uint64_t>(prm->num_heads);
        o0.maxSizes[3] = o0.minSizes[3] = 1;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = o0;
        o1.maxSizes[2] = o1.minSizes[2] = static_cast<uint64_t>(prm->num_kv_heads);
        auto& o2 = out->outputTensors[2]->geometry;
        o2 = qgg;
        o2.maxSizes[0] = o2.minSizes[0] = static_cast<uint64_t>(prm->num_heads) * 256;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_sample_tree_accept_i32")) {
        const uint64_t sizes[5] = {19, 8, 8, 4, 7};
        for (int i = 0; i < 5; ++i) {
            auto& g = out->outputTensors[i]->geometry;
            std::memset(&g, 0, sizeof(TensorGeometry));
            g.dims = 1;
            g.dataType = DATA_I32;
            g.maxSizes[0] = g.minSizes[0] = sizes[i];
        }
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_dual_rmsnorm_cat_quant_fp8")) {
        const auto& eg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = eg; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = eg.maxSizes[0] * 2;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = eg; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = 1;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_moss_situ_quant_fp8")) {
        const auto& yg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = yg; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = yg.maxSizes[0] / 2;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = yg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_moss_qkv_prep_fp8")) {
        const auto* prm = static_cast<const MossQkvPrepParams*>(p->nodeParams.nodeParams);
        const auto& qg = p->inputTensors[0]->geometry;
        uint64_t rows = qg.maxSizes[1];
        int mode = prm->aligned;
        uint64_t k_pad = (mode == 2) ? (((rows + 511) / 512) * 512) : (((rows + 127) / 128) * 128);
        uint64_t qk_dim = (mode == 0) ? 192 : 128;
        uint64_t d0s[3] = {qk_dim, qk_dim, (mode == 2) ? 256ULL : 128ULL};
        uint64_t d1s[3] = {rows, k_pad, (mode == 2) ? (k_pad / 2) : k_pad};
        for (int i = 0; i < 3; ++i) {
            auto& o = out->outputTensors[i]->geometry;
            std::memset(&o, 0, sizeof(TensorGeometry));
            o.dims = 3;
            o.dataType = (i == 2) ? DATA_F8_143 : DATA_BF16;
            o.maxSizes[0] = o.minSizes[0] = d0s[i];
            o.maxSizes[1] = o.minSizes[1] = d1s[i];
            o.maxSizes[2] = o.minSizes[2] = 24;
        }
        auto& o3 = out->outputTensors[3]->geometry;
        std::memset(&o3, 0, sizeof(TensorGeometry));
        o3.dims = 2; o3.dataType = DATA_F32;
        o3.maxSizes[0] = o3.minSizes[0] = 64;
        o3.maxSizes[1] = o3.minSizes[1] = 24;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_moss_res_adaln_quant_fp8")) {
        const auto& xg = p->inputTensors[0]->geometry;
        out->outputTensors[0]->geometry = xg;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = xg; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry;
        std::memset(&o2, 0, sizeof(TensorGeometry));
        o2.dims = 1; o2.dataType = DATA_F32;
        o2.maxSizes[0] = o2.minSizes[0] = xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_moss_hnd_scale_quant_fp8")
        || !std::strcmp(name, "comfy_moss_hnd_scale_sum_quant_fp8")) {
        const auto& ag = p->inputTensors[0]->geometry;
        uint64_t rows = ag.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = 3072;
        o0.maxSizes[1] = o0.minSizes[1] = rows;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = rows;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_moss_expmax_fp8")) {
        const auto& sg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = sg; o0.dataType = DATA_F8_143;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = sg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_qwen_expmax_bf16")) {
        const auto& sg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = sg; o0.dataType = DATA_BF16;
        for (int oi = 1; oi <= 2; ++oi) {
            auto& ox = out->outputTensors[oi]->geometry;
            std::memset(&ox, 0, sizeof(TensorGeometry));
            ox.dims = 1; ox.dataType = DATA_F32;
            ox.maxSizes[0] = ox.minSizes[0] = sg.maxSizes[1];
        }
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_qwen_expmax_fp8")) {
        const auto& sg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = sg; o0.dataType = DATA_F8_143;
        for (int oi = 1; oi <= 2; ++oi) {
            auto& ox = out->outputTensors[oi]->geometry;
            std::memset(&ox, 0, sizeof(TensorGeometry));
            ox.dims = 1; ox.dataType = DATA_F32;
            ox.maxSizes[0] = ox.minSizes[0] = sg.maxSizes[1];
        }
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_qwen_qk_rope_fp8")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t P = p->inputTensors[2]->geometry.maxSizes[2];
        uint64_t k_pad = ((P + Q + 255) / 256) * 256;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3; o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = 128;
        o0.maxSizes[1] = o0.minSizes[1] = Q;
        o0.maxSizes[2] = o0.minSizes[2] = 32;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 3; o1.dataType = DATA_BF16;
        o1.maxSizes[0] = o1.minSizes[0] = 128;
        o1.maxSizes[1] = o1.minSizes[1] = k_pad;
        o1.maxSizes[2] = o1.minSizes[2] = 32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_qwen_v_quant_fp8")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t P = p->inputTensors[1]->geometry.maxSizes[2];
        uint64_t k_pad = ((P + Q + 255) / 256) * 256;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = 256;
        o0.maxSizes[1] = o0.minSizes[1] = k_pad / 2;
        o0.maxSizes[2] = o0.minSizes[2] = 32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_qwen_hnd_scale_sum_quant_fp8")) {
        uint64_t rows = p->inputTensors[0]->geometry.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = 4096;
        o0.maxSizes[1] = o0.minSizes[1] = rows;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = rows;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_qwen_res_adaln_quant_fp8")) {
        const auto& xg = p->inputTensors[0]->geometry;
        const auto* prm = static_cast<const QwenResAdalnParams*>(p->nodeParams.nodeParams);
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = xg;
        if (!prm || !prm->has_res) {
            o0.maxSizes[0] = o0.minSizes[0] = 1;
            o0.maxSizes[1] = o0.minSizes[1] = 1;
        }
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = xg; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry;
        std::memset(&o2, 0, sizeof(TensorGeometry));
        o2.dims = 1; o2.dataType = DATA_F32;
        o2.maxSizes[0] = o2.minSizes[0] = xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_vae_rmsnorm_silu_bf16")) {
        const auto* prm = static_cast<const VaeRmsNormSiluParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = xg;
        o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = static_cast<uint64_t>(prm->n_len);
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_vae_dupup2d_add_bf16")) {
        const auto* prm = static_cast<const VaeDupUp2dAddParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = xg;
        o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = xg.maxSizes[0] * 2;
        o0.maxSizes[1] = o0.minSizes[1] = xg.maxSizes[1] * 2;
        o0.maxSizes[2] = o0.minSizes[2] = static_cast<uint64_t>(prm->c_out);
        o0.maxSizes[3] = o0.minSizes[3] = xg.maxSizes[3];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_qwen3vl_qk_norm_rope_bf16")) {
        const auto* prm = static_cast<const Qwen3VlQkNormRopeParams*>(p->nodeParams.nodeParams);
        const auto& qg = p->inputTensors[0]->geometry;
        uint64_t rows = qg.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 4; o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = 128;
        o0.maxSizes[1] = o0.minSizes[1] = rows;
        o0.maxSizes[2] = o0.minSizes[2] = static_cast<uint64_t>(prm->num_heads);
        o0.maxSizes[3] = o0.minSizes[3] = 1;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = o0;
        o1.maxSizes[2] = o1.minSizes[2] = static_cast<uint64_t>(prm->num_kv_heads);
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_qwen3vl_sample_step_i32")) {
        for (int i = 0; i < 2; ++i) {
            auto& oi = out->outputTensors[i]->geometry;
            std::memset(&oi, 0, sizeof(TensorGeometry));
            oi.dims = 1; oi.dataType = DATA_I32;
            oi.maxSizes[0] = oi.minSizes[0] = 1;
        }
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_krea2_res_adaln_quant_fp8")) {
        const auto& xg = p->inputTensors[0]->geometry;
        const auto* prm = static_cast<const Krea2ResAdalnParams*>(p->nodeParams.nodeParams);
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = xg;
        if (!prm || !prm->has_res) {
            o0.maxSizes[0] = o0.minSizes[0] = 1;
            o0.maxSizes[1] = o0.minSizes[1] = 1;
        }
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = xg; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry;
        std::memset(&o2, 0, sizeof(TensorGeometry));
        o2.dims = 1; o2.dataType = DATA_F32;
        o2.maxSizes[0] = o2.minSizes[0] = xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_krea2_gqa_qk_rope_fp8")) {
        const auto* prm = static_cast<const Krea2GqaQkRopeParams*>(p->nodeParams.nodeParams);
        uint64_t L = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t pa = (prm && prm->pad_align > 0) ? static_cast<uint64_t>(prm->pad_align) : 1ULL;
        uint64_t k_pad = ((L + pa - 1ULL) / pa) * pa;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3; o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = 128;
        o0.maxSizes[1] = o0.minSizes[1] = L;
        o0.maxSizes[2] = o0.minSizes[2] = static_cast<uint64_t>(prm->heads);
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 3; o1.dataType = DATA_BF16;
        o1.maxSizes[0] = o1.minSizes[0] = 128;
        o1.maxSizes[1] = o1.minSizes[1] = k_pad;
        o1.maxSizes[2] = o1.minSizes[2] = static_cast<uint64_t>(prm->kvheads);
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_krea2_gqa_v_quant_fp8")) {
        const auto* prm = static_cast<const Krea2GqaVQuantParams*>(p->nodeParams.nodeParams);
        uint64_t L = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t k_pad = ((L + 255ULL) / 256ULL) * 256ULL;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = 256;
        o0.maxSizes[1] = o0.minSizes[1] = k_pad / 2;
        o0.maxSizes[2] = o0.minSizes[2] = static_cast<uint64_t>(prm->kvheads);
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "comfy_krea2_hnd_gate_quant_fp8")) {
        const auto* prm = static_cast<const Krea2HndGateQuantParams*>(p->nodeParams.nodeParams);
        uint64_t rows = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t dim = static_cast<uint64_t>(prm->heads) * 128ULL;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = dim;
        o0.maxSizes[1] = o0.minSizes[1] = rows;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = rows;
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}

extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "comfy_topk_s1_bmax")) {
        if (p->inputTensorNr != 3 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const TopkS1Params*>(p->nodeParams.nodeParams);
        const auto& lg = p->inputTensors[0].geometry;
        const auto& an = p->inputTensors[2].geometry;
        int vocab = int(lg.maxSizes[0]);
        int rows = int(lg.maxSizes[1]);
        int anc_w = int(an.maxSizes[0]);
        int num_blocks = (vocab + 127) / 128;
        int num_groups = (num_blocks + 63) / 64;
        uint32_t sp[] = {uint32_t(vocab), uint32_t(rows), uint32_t(anc_w), uint32_t(num_blocks),
                         uint32_t(prm->has_pen), f2u(prm->pres_pen), f2u(prm->rep_pen), f2u(prm->inv_rep_pen)};
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = num_groups;
        out->indexSpaceGeometry[1] = rows;
        set_all_required(out, 3, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 8;
        return copy_elf(out, topk_s1_start, topk_s1_end);
    }
    if (!std::strcmp(name, "comfy_topk_s2_blocks")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const TopkS2Params*>(p->nodeParams.nodeParams);
        const auto& bm = p->inputTensors[0].geometry;
        uint32_t sp[] = {uint32_t(bm.maxSizes[0]), uint32_t(bm.maxSizes[1]), uint32_t(prm->k)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = bm.maxSizes[1];
        set_all_required(out, 1, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, topk_s2_start, topk_s2_end);
    }
    if (!std::strcmp(name, "comfy_topk_s3_extract")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const TopkS3Params*>(p->nodeParams.nodeParams);
        const auto& lg = p->inputTensors[0].geometry;
        const auto& an = p->inputTensors[2].geometry;
        uint32_t sp[] = {uint32_t(lg.maxSizes[0]), uint32_t(lg.maxSizes[1]), uint32_t(prm->k),
                         uint32_t(an.maxSizes[0]), uint32_t(prm->has_pen),
                         f2u(prm->pres_pen), f2u(prm->rep_pen), f2u(prm->inv_rep_pen)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = lg.maxSizes[1];
        set_all_required(out, 4, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 8;
        return copy_elf(out, topk_s3_start, topk_s3_end);
    }
    if (!std::strcmp(name, "comfy_gdn_rec_f32")) {
        if (p->inputTensorNr != 8 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const GdnRecParams*>(p->nodeParams.nodeParams);
        const auto& st = p->inputTensors[0].geometry;
        const auto& cc = p->inputTensors[2].geometry;
        if (st.dataType != DATA_F32 || st.dims != 4 || st.maxSizes[0] != 64 || st.maxSizes[1] != 32
            || (prm->v_hd % 64) != 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        int batches = int(st.maxSizes[3]);
        int rows = int(cc.maxSizes[1]);
        int sp[] = {prm->v_hd, prm->vh, prm->kh, batches, rows};
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(prm->vh) * static_cast<uint64_t>(prm->v_hd / 64);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>(batches);
        out->preferredSplitDim = 1;
        set_all_required(out, 8, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, gdn_rec_start, gdn_rec_end);
    }
    if (!std::strcmp(name, "comfy_gdn_conv_bf16")) {
        if (p->inputTensorNr != 7 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const GdnConvParams*>(p->nodeParams.nodeParams);
        const auto& cp = p->inputTensors[2].geometry;
        int channels = int(cp.maxSizes[0]);
        int rows = int(cp.maxSizes[1]);
        int batches = int(cp.maxSizes[2]);
        int sp[] = {channels, batches, rows, prm->has_bias};
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = (channels + 127) / 128;
        out->indexSpaceGeometry[1] = batches;
        set_all_required(out, 7, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, gdn_conv_start, gdn_conv_end);
    }
    if (!std::strcmp(name, "comfy_rmsnorm_quant_fp8")) {
        if (p->inputTensorNr != 3 || p->outputTensorNr != 4) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const RmsQuantParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        uint32_t sp[] = {uint32_t(xg.maxSizes[0]), uint32_t(xg.maxSizes[1]),
                         uint32_t(prm->has_res), uint32_t(prm->add_one),
                         uint32_t(prm->store_norm), f2u(prm->eps)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = xg.maxSizes[1];
        set_all_required(out, 3, 4);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 6;
        return copy_elf(out, rms_q_start, rms_q_end);
    }
    if (!std::strcmp(name, "comfy_gated_rmsnorm_quant_fp8")) {
        if (p->inputTensorNr != 3 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const GatedRmsQuantParams*>(p->nodeParams.nodeParams);
        const auto& zg = p->inputTensors[1].geometry;
        uint32_t sp[] = {uint32_t(prm->vh), uint32_t(zg.maxSizes[1]), f2u(prm->eps)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = zg.maxSizes[1];
        set_all_required(out, 3, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, gated_rms_q_start, gated_rms_q_end);
    }
    if (!std::strcmp(name, "comfy_sig_mul_quant_fp8")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& xg = p->inputTensors[0].geometry;
        uint32_t sp[] = {uint32_t(xg.maxSizes[0]), uint32_t(xg.maxSizes[1])};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = xg.maxSizes[1];
        set_all_required(out, 2, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 2;
        return copy_elf(out, sig_mul_q_start, sig_mul_q_end);
    }
    if (!std::strcmp(name, "comfy_silu_mul_quant_s1")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& gg = p->inputTensors[0].geometry;
        int dim = int(gg.maxSizes[0]);
        int rows = int(gg.maxSizes[1]);
        int ch = silu_chunks(dim, rows);
        int csz = silu_chunk_sz(dim, ch);
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(ch), uint32_t(csz)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(ch) * static_cast<uint64_t>(rows);
        set_all_required(out, 2, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, silu_mul_s1_start, silu_mul_s1_end);
    }
    if (!std::strcmp(name, "comfy_silu_mul_quant_s2")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& yg = p->inputTensors[0].geometry;
        int dim = int(yg.maxSizes[0]);
        int rows = int(yg.maxSizes[1]);
        int ch = silu_chunks(dim, rows);
        int csz = silu_chunk_sz(dim, ch);
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(ch), uint32_t(csz)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(ch) * static_cast<uint64_t>(rows);
        set_all_required(out, 2, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, silu_mul_s2_start, silu_mul_s2_end);
    }
    if (!std::strcmp(name, "comfy_qk_norm_rope_bf16")) {
        if (p->inputTensorNr != 5 || p->outputTensorNr != 3) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const QkNormRopeParams*>(p->nodeParams.nodeParams);
        const auto& qgg = p->inputTensors[0].geometry;
        uint32_t sp[] = {uint32_t(prm->num_heads), uint32_t(prm->num_kv_heads),
                         uint32_t(qgg.maxSizes[1]), uint32_t(prm->add_one), f2u(prm->eps)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(prm->num_heads + prm->num_kv_heads);
        set_all_required(out, 5, 3);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, qk_norm_rope_start, qk_norm_rope_end);
    }
    if (!std::strcmp(name, "comfy_sample_tree_accept_i32")) {
        if (p->inputTensorNr != 7 || p->outputTensorNr != 5) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const SampleTreeAcceptParams*>(p->nodeParams.nodeParams);
        const auto& ti = p->inputTensors[1].geometry;
        const auto& tp = p->inputTensors[3].geometry;
        int k = int(ti.maxSizes[0]);
        int rows = int(ti.maxSizes[1]);
        int topk_k = int(tp.maxSizes[0]);
        uint32_t sp[] = {uint32_t(rows), uint32_t(k), uint32_t(prm->depth), uint32_t(topk_k),
                         uint32_t(prm->do_sample), uint32_t(prm->adaptive),
                         f2u(prm->inv_temp), f2u(prm->top_p), f2u(prm->min_p)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 1;
        set_all_required(out, 7, 5);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 9;
        return copy_elf(out, sample_accept_start, sample_accept_end);
    }
    if (!std::strcmp(name, "comfy_dual_rmsnorm_cat_quant_fp8")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const DualRmsCatQuantParams*>(p->nodeParams.nodeParams);
        const auto& eg = p->inputTensors[0].geometry;
        uint32_t sp[] = {uint32_t(eg.maxSizes[0]), uint32_t(eg.maxSizes[1]),
                         uint32_t(prm->add_one), f2u(prm->eps)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = eg.maxSizes[1];
        set_all_required(out, 4, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, dual_rms_cat_start, dual_rms_cat_end);
    }
    if (!std::strcmp(name, "comfy_moss_situ_quant_fp8")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& yg = p->inputTensors[0].geometry;
        uint64_t width = yg.maxSizes[0];
        uint64_t dim = width / 2;
        uint64_t rows = yg.maxSizes[1];
        if (yg.dims != 2 || yg.dataType != DATA_BF16 || (width & 1) || dim == 0 || (dim % 256) != 0 || dim > 8192)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0];
        std::memset(&ia, 0, sizeof(TensorAccessPattern));
        ia.allRequired = 0;
        ia.fullyAccessedOnce = 1;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(width - 1), true};
        ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0;
        o0.noRmwAccess = 1;
        o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0;
        o1.noRmwAccess = 1;
        o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 2;
        return copy_elf(out, moss_situ_q_start, moss_situ_q_end);
    }
    if (!std::strcmp(name, "comfy_moss_qkv_prep_fp8")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 4) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const MossQkvPrepParams*>(p->nodeParams.nodeParams);
        const auto& qg = p->inputTensors[0].geometry;
        uint64_t rows = qg.maxSizes[1];
        if (qg.dims != 2 || qg.dataType != DATA_BF16 || qg.maxSizes[0] != 9216 || rows == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        int mode = prm->aligned;
        uint64_t k_pad = 0;
        uint64_t qk_dim = 128;
        if (mode == 2) {
            k_pad = ((rows + 511) / 512) * 512;
            qk_dim = 128;
        } else if (mode == 0 || mode == 1) {
            k_pad = ((rows + 127) / 128) * 128;
            int is_aligned = (k_pad == rows) ? 1 : 0;
            if (mode != is_aligned)
                return GLUE_INCOMPATIBLE_INPUT_SIZE;
            qk_dim = is_aligned ? 128 : 192;
        } else {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 24;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        uint64_t d0s[3] = {qk_dim, qk_dim, (mode == 2) ? 256ULL : 128ULL};
        uint64_t d1s[3] = {rows, k_pad, (mode == 2) ? (k_pad / 2) : k_pad};
        for (uint32_t i = 0; i < 3; ++i) {
            auto& oa = out->outputTensorAccessPattern[i];
            std::memset(&oa, 0, sizeof(TensorAccessPattern));
            oa.allRequired = 0;
            oa.noRmwAccess = 1;
            oa.fullyWritten = 1;
            oa.mapping[0] = {0, 0.0f, 0.0f, float(d0s[i] - 1), true};
            oa.mapping[1] = {0, 0.0f, 0.0f, float(d1s[i] - 1), true};
            oa.mapping[2] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        auto& os = out->outputTensorAccessPattern[3];
        std::memset(&os, 0, sizeof(TensorAccessPattern));
        os.allRequired = 0;
        os.noRmwAccess = 1;
        os.fullyWritten = 1;
        os.mapping[0] = {0, 0.0f, 0.0f, 63.0f, true};
        os.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows), uint32_t(k_pad), uint32_t(qk_dim), uint32_t(mode),
                         f2u(prm->eps), f2u(prm->q_scale), f2u(prm->k_scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 7;
        return copy_elf(out, moss_qkv_prep_start, moss_qkv_prep_end);
    }
    if (!std::strcmp(name, "comfy_moss_res_adaln_quant_fp8")) {
        if (p->inputTensorNr != 5 || p->outputTensorNr != 3) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const MossResAdalnParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        uint64_t dim = xg.maxSizes[0];
        uint64_t rows = xg.maxSizes[1];
        if (xg.dims != 2 || xg.dataType != DATA_BF16 || dim == 0 || (dim % 256) != 0 || dim > 3072 || rows == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        for (uint32_t i = 0; i < 2; ++i) {
            auto& ia = out->inputTensorAccessPattern[i];
            std::memset(&ia, 0, sizeof(TensorAccessPattern));
            ia.allRequired = 0;
            ia.fullyAccessedOnce = 1;
            ia.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        for (uint32_t i = 2; i < 5; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        for (uint32_t i = 0; i < 2; ++i) {
            auto& oa = out->outputTensorAccessPattern[i];
            std::memset(&oa, 0, sizeof(TensorAccessPattern));
            oa.allRequired = 0;
            oa.noRmwAccess = 1;
            oa.fullyWritten = 1;
            oa.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            oa.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        auto& o2 = out->outputTensorAccessPattern[2];
        std::memset(&o2, 0, sizeof(TensorAccessPattern));
        o2.allRequired = 0;
        o2.noRmwAccess = 1;
        o2.fullyWritten = 1;
        o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), f2u(1.0f / float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, moss_res_adaln_q_start, moss_res_adaln_q_end);
    }
    if (!std::strcmp(name, "comfy_moss_hnd_scale_quant_fp8")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& ag = p->inputTensors[0].geometry;
        uint64_t rows = ag.maxSizes[1];
        if (ag.dims != 3 || ag.dataType != DATA_BF16 || ag.maxSizes[0] != 128 || ag.maxSizes[2] != 24 || rows == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0;
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        ia0.mapping[2] = {0, 0.0f, 0.0f, 23.0f, true};
        std::memset(&out->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[1].allRequired = 1;
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0;
        o0.noRmwAccess = 1;
        o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 3071.0f, true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0;
        o1.noRmwAccess = 1;
        o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 1;
        return copy_elf(out, moss_hnd_scale_q_start, moss_hnd_scale_q_end);
    }
    if (!std::strcmp(name, "comfy_moss_hnd_scale_sum_quant_fp8")) {
        if (p->inputTensorNr != 3 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& ag = p->inputTensors[0].geometry;
        const auto& hg = p->inputTensors[1].geometry;
        const auto& sg = p->inputTensors[2].geometry;
        uint64_t rows = ag.maxSizes[1];
        if (ag.dims != 3 || ag.dataType != DATA_BF16 || ag.maxSizes[0] != 128 || ag.maxSizes[2] != 24 || rows == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (hg.dims != 2 || hg.dataType != DATA_F32 || hg.maxSizes[0] != 64 || hg.maxSizes[1] != 24)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (sg.dims != 2 || sg.dataType != DATA_F32 || sg.maxSizes[0] < rows || sg.maxSizes[1] != 24)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0;
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        ia0.mapping[2] = {0, 0.0f, 0.0f, 23.0f, true};
        std::memset(&out->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[1].allRequired = 1;
        std::memset(&out->inputTensorAccessPattern[2], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[2].allRequired = 1;
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0;
        o0.noRmwAccess = 1;
        o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 3071.0f, true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0;
        o1.noRmwAccess = 1;
        o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 1;
        return copy_elf(out, moss_hnd_scale_sum_q_start, moss_hnd_scale_sum_q_end);
    }
    if (!std::strcmp(name, "comfy_moss_expmax_fp8")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const MossExpMaxParams*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0].geometry;
        uint64_t k_pad = sg.maxSizes[0];
        uint64_t rows = sg.maxSizes[1];
        if (sg.dims != 2 || sg.dataType != DATA_BF16 || k_pad < 256 || (k_pad % 256) != 0 || rows == 0
            || !prm || prm->valid_keys <= 0 || static_cast<uint64_t>(prm->valid_keys) > k_pad)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0];
        std::memset(&ia, 0, sizeof(TensorAccessPattern));
        ia.allRequired = 0;
        ia.fullyAccessedOnce = 1;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
        ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0;
        o0.noRmwAccess = 1;
        o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0;
        o1.noRmwAccess = 1;
        o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, moss_expmax_fp8_start, moss_expmax_fp8_end);
    }
    if (!std::strcmp(name, "comfy_qwen_expmax_bf16")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 3) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const MossExpMaxParams*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0].geometry;
        uint64_t k_pad = sg.maxSizes[0];
        uint64_t rows = sg.maxSizes[1];
        if (sg.dims != 2 || sg.dataType != DATA_BF16 || k_pad < 128 || (k_pad % 128) != 0 || rows == 0
            || !prm || prm->valid_keys <= 0 || static_cast<uint64_t>(prm->valid_keys) > k_pad)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0];
        std::memset(&ia, 0, sizeof(TensorAccessPattern));
        ia.allRequired = 0;
        ia.fullyAccessedOnce = 0;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
        ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0;
        o0.noRmwAccess = 1;
        o0.fullyWritten = 1;
        o0.inputsReusability = 1;
        o0.inputReusabilityBinding = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        for (int oi = 1; oi <= 2; ++oi) {
            auto& ox = out->outputTensorAccessPattern[oi];
            std::memset(&ox, 0, sizeof(TensorAccessPattern));
            ox.allRequired = 0;
            ox.noRmwAccess = 1;
            ox.fullyWritten = 1;
            ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, qwen_expmax_bf16_start, qwen_expmax_bf16_end);
    }
    if (!std::strcmp(name, "comfy_qwen_expmax_fp8")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 3) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const MossExpMaxParams*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0].geometry;
        uint64_t k_pad = sg.maxSizes[0];
        uint64_t rows = sg.maxSizes[1];
        if (sg.dims != 2 || sg.dataType != DATA_BF16 || k_pad < 256 || (k_pad % 256) != 0 || rows == 0
            || !prm || prm->valid_keys <= 0 || static_cast<uint64_t>(prm->valid_keys) > k_pad)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0];
        std::memset(&ia, 0, sizeof(TensorAccessPattern));
        ia.allRequired = 0;
        ia.fullyAccessedOnce = (k_pad <= 14336) ? 1 : 0;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
        ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0;
        o0.noRmwAccess = 1;
        o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        for (int oi = 1; oi <= 2; ++oi) {
            auto& ox = out->outputTensorAccessPattern[oi];
            std::memset(&ox, 0, sizeof(TensorAccessPattern));
            ox.allRequired = 0;
            ox.noRmwAccess = 1;
            ox.fullyWritten = 1;
            ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, qwen_expmax_fp8_start, qwen_expmax_fp8_end);
    }
    if (!std::strcmp(name, "comfy_qwen_qk_rope_fp8")) {
        if (p->inputTensorNr != 6 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const QwenQkRopeParams*>(p->nodeParams.nodeParams);
        const auto& qg = p->inputTensors[0].geometry;
        const auto& kg = p->inputTensors[1].geometry;
        const auto& pkg = p->inputTensors[2].geometry;
        const auto& peg = p->inputTensors[5].geometry;
        uint64_t Q = qg.maxSizes[1];
        uint64_t P = pkg.maxSizes[2];
        if (!prm || prm->chunks <= 0 || qg.dims != 2 || kg.dims != 2 || pkg.dims != 3 || peg.dims != 2
            || qg.dataType != DATA_BF16 || kg.dataType != DATA_BF16 || pkg.dataType != DATA_BF16 || peg.dataType != DATA_F32
            || qg.maxSizes[0] != 4096 || kg.maxSizes[0] != 4096 || kg.maxSizes[1] != Q
            || pkg.maxSizes[0] != 128 || pkg.maxSizes[1] != 32 || peg.maxSizes[0] != 128 || peg.maxSizes[1] != Q
            || Q == 0 || P == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint64_t k_pad = ((P + Q + 255) / 256) * 256;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 32ULL * static_cast<uint64_t>(prm->chunks);
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        set_all_required(out, 6, 2);
        out->outputTensorAccessPattern[0].fullyWritten = 1;
        out->outputTensorAccessPattern[1].fullyWritten = 1;
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(k_pad), uint32_t(prm->chunks),
                         f2u(prm->eps), f2u(prm->q_scale), f2u(prm->k_scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 7;
        return copy_elf(out, qwen_qk_rope_fp8_start, qwen_qk_rope_fp8_end);
    }
    if (!std::strcmp(name, "comfy_qwen_v_quant_fp8")) {
        if (p->inputTensorNr != 3 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const QwenVQuantParams*>(p->nodeParams.nodeParams);
        const auto& vg = p->inputTensors[0].geometry;
        const auto& pvg = p->inputTensors[1].geometry;
        const auto& vsg = p->inputTensors[2].geometry;
        uint64_t Q = vg.maxSizes[1];
        uint64_t P = pvg.maxSizes[2];
        if (!prm || prm->chunks <= 0 || vg.dims != 2 || pvg.dims != 3 || vsg.dims != 2
            || vg.dataType != DATA_BF16 || pvg.dataType != DATA_BF16 || vsg.dataType != DATA_F32
            || vg.maxSizes[0] != 4096 || pvg.maxSizes[0] != 128 || pvg.maxSizes[1] != 32
            || vsg.maxSizes[0] != 64 || vsg.maxSizes[1] != 32 || Q == 0 || P == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint64_t k_pad = ((P + Q + 255) / 256) * 256;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 32ULL * static_cast<uint64_t>(prm->chunks);
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        set_all_required(out, 3, 1);
        out->outputTensorAccessPattern[0].fullyWritten = 1;
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(k_pad), uint32_t(prm->chunks)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, qwen_v_quant_fp8_start, qwen_v_quant_fp8_end);
    }
    if (!std::strcmp(name, "comfy_qwen_hnd_scale_sum_quant_fp8")) {
        if (p->inputTensorNr != 3 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& ag = p->inputTensors[0].geometry;
        const auto& hg = p->inputTensors[1].geometry;
        const auto& sg = p->inputTensors[2].geometry;
        uint64_t rows = ag.maxSizes[1];
        if (ag.dims != 3 || ag.dataType != DATA_BF16 || ag.maxSizes[0] != 128 || ag.maxSizes[2] != 32 || rows == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (hg.dims != 2 || hg.dataType != DATA_F32 || hg.maxSizes[0] != 64 || hg.maxSizes[1] != 32)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (sg.dims != 2 || sg.dataType != DATA_F32 || sg.maxSizes[0] < rows || sg.maxSizes[1] != 32)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0;
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        ia0.mapping[2] = {0, 0.0f, 0.0f, 31.0f, true};
        std::memset(&out->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[1].allRequired = 1;
        std::memset(&out->inputTensorAccessPattern[2], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[2].allRequired = 1;
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0;
        o0.noRmwAccess = 1;
        o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 4095.0f, true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0;
        o1.noRmwAccess = 1;
        o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 1;
        return copy_elf(out, qwen_hnd_scale_sum_q_start, qwen_hnd_scale_sum_q_end);
    }
    if (!std::strcmp(name, "comfy_qwen_res_adaln_quant_fp8")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 3) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const QwenResAdalnParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        uint64_t dim = xg.maxSizes[0];
        uint64_t rows = xg.maxSizes[1];
        if (!prm || xg.dims != 2 || xg.dataType != DATA_BF16 || dim == 0 || (dim % 256) != 0 || dim > 4096 || rows == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0;
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& ia1 = out->inputTensorAccessPattern[1];
        std::memset(&ia1, 0, sizeof(TensorAccessPattern));
        if (prm->has_res) {
            ia1.allRequired = 0;
            ia1.fullyAccessedOnce = 1;
            ia1.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            ia1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        } else {
            ia1.allRequired = 1;
        }
        for (int i = 2; i < 4; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.noRmwAccess = 1;
        if (prm->has_res) {
            o0.allRequired = 0;
            o0.fullyWritten = 1;
            o0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        } else {
            o0.allRequired = 1;
        }
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0;
        o1.noRmwAccess = 1;
        o1.fullyWritten = 1;
        o1.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        o1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o2 = out->outputTensorAccessPattern[2];
        std::memset(&o2, 0, sizeof(TensorAccessPattern));
        o2.allRequired = 0;
        o2.noRmwAccess = 1;
        o2.fullyWritten = 1;
        o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(prm->has_res), f2u(1.0f / float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, qwen_res_adaln_q_start, qwen_res_adaln_q_end);
    }
    if (!std::strcmp(name, "comfy_vae_rmsnorm_silu_bf16")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VaeRmsNormSiluParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        const auto& gg = p->inputTensors[1].geometry;
        if (!prm || xg.dims != 3 || xg.dataType != DATA_BF16 || gg.dims != 1 || gg.dataType != DATA_BF16)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint64_t N_full = xg.maxSizes[0];
        uint64_t C = xg.maxSizes[1];
        uint64_t B = xg.maxSizes[2];
        if (C == 0 || B == 0 || gg.maxSizes[0] != C || prm->n_offset < 0 || prm->n_len <= 0
            || static_cast<uint64_t>(prm->n_offset) + static_cast<uint64_t>(prm->n_len) > N_full)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint64_t n_blocks = (static_cast<uint64_t>(prm->n_len) + 255) / 256;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = B * n_blocks;
        out->preferredSplitDim = 0;
        set_all_required(out, 2, 1);
        uint32_t sp[] = {
            uint32_t(C), uint32_t(B), uint32_t(prm->n_offset), uint32_t(prm->n_len),
            uint32_t(n_blocks), uint32_t(prm->do_silu), f2u(prm->scale),
        };
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 7;
        return copy_elf(out, vae_rmsnorm_silu_bf16_start, vae_rmsnorm_silu_bf16_end);
    }
    if (!std::strcmp(name, "comfy_vae_dupup2d_add_bf16")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VaeDupUp2dAddParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        const auto& mg = p->inputTensors[1].geometry;
        if (!prm || xg.dims != 4 || xg.dataType != DATA_BF16 || mg.dims != 4 || mg.dataType != DATA_BF16)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint64_t W = xg.maxSizes[0];
        uint64_t H = xg.maxSizes[1];
        uint64_t C_in = xg.maxSizes[2];
        uint64_t B = xg.maxSizes[3];
        if (W == 0 || H == 0 || B == 0 || prm->c_out <= 0 || prm->mode < 0 || prm->mode > 3)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint64_t C_out = static_cast<uint64_t>(prm->c_out);
        uint64_t expected_cin = (prm->mode == 0) ? C_out : ((prm->mode == 3) ? (C_out * 4) : (C_out * 2));
        if (C_in != expected_cin) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (prm->has_main) {
            if (mg.maxSizes[0] != W * 2 || mg.maxSizes[1] != H * 2 || mg.maxSizes[2] != C_out || mg.maxSizes[3] != B)
                return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = B * C_out * H;
        out->preferredSplitDim = 0;
        set_all_required(out, 2, 1);
        uint32_t sp[] = {
            uint32_t(W), uint32_t(H), uint32_t(C_out), uint32_t(B),
            uint32_t(prm->mode), uint32_t(prm->has_main),
        };
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 6;
        return copy_elf(out, vae_dupup2d_add_bf16_start, vae_dupup2d_add_bf16_end);
    }
    if (!std::strcmp(name, "comfy_qwen3vl_qk_norm_rope_bf16")) {
        if (p->inputTensorNr != 6 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const Qwen3VlQkNormRopeParams*>(p->nodeParams.nodeParams);
        const auto& qg = p->inputTensors[0].geometry;
        if (!prm || qg.dims != 2 || qg.dataType != DATA_BF16)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(prm->num_heads), uint32_t(prm->num_kv_heads),
            uint32_t(qg.maxSizes[1]), uint32_t(prm->add_one), f2u(prm->eps),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(prm->num_heads + prm->num_kv_heads);
        out->preferredSplitDim = 0;
        set_all_required(out, 6, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, qwen3vl_qk_norm_rope_start, qwen3vl_qk_norm_rope_end);
    }
    if (!std::strcmp(name, "comfy_qwen3vl_sample_step_i32")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const Qwen3VlSampleStepParams*>(p->nodeParams.nodeParams);
        const auto& ti = p->inputTensors[1].geometry;
        int k = int(ti.maxSizes[0]);
        if (!prm || k <= 0 || k > 64)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(k), uint32_t(prm->do_sample),
            f2u(prm->inv_temp), f2u(prm->top_p), f2u(prm->min_p),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 1;
        set_all_required(out, 4, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, qwen3vl_sample_step_start, qwen3vl_sample_step_end);
    }
    if (!std::strcmp(name, "comfy_krea2_res_adaln_quant_fp8")) {
        if (p->inputTensorNr != 5 || p->outputTensorNr != 3) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const Krea2ResAdalnParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        uint64_t dim = xg.maxSizes[0];
        uint64_t rows = xg.maxSizes[1];
        if (!prm || xg.dims != 2 || xg.dataType != DATA_BF16 || dim == 0 || (dim % 256) != 0 || dim > 6144 || rows == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0;
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& ia1 = out->inputTensorAccessPattern[1];
        std::memset(&ia1, 0, sizeof(TensorAccessPattern));
        if (prm->has_res) {
            ia1.allRequired = 0;
            ia1.fullyAccessedOnce = 1;
            ia1.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            ia1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        } else {
            ia1.allRequired = 1;
        }
        for (int i = 2; i < 5; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.noRmwAccess = 1;
        if (prm->has_res) {
            o0.allRequired = 0;
            o0.fullyWritten = 1;
            o0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        } else {
            o0.allRequired = 1;
        }
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0;
        o1.noRmwAccess = 1;
        o1.fullyWritten = 1;
        o1.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        o1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o2 = out->outputTensorAccessPattern[2];
        std::memset(&o2, 0, sizeof(TensorAccessPattern));
        o2.allRequired = 0;
        o2.noRmwAccess = 1;
        o2.fullyWritten = 1;
        o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(prm->has_res), f2u(1.0f / float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, krea2_res_adaln_q_start, krea2_res_adaln_q_end);
    }
    if (!std::strcmp(name, "comfy_krea2_gqa_qk_rope_fp8")) {
        if (p->inputTensorNr != 5 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const Krea2GqaQkRopeParams*>(p->nodeParams.nodeParams);
        const auto& qg = p->inputTensors[0].geometry;
        const auto& kg = p->inputTensors[1].geometry;
        const auto& peg = p->inputTensors[4].geometry;
        uint64_t L = qg.maxSizes[1];
        if (!prm || prm->heads <= 0 || prm->kvheads <= 0 || prm->pad_align <= 0
            || qg.dims != 2 || kg.dims != 2 || peg.dims != 2
            || qg.dataType != DATA_BF16 || kg.dataType != DATA_BF16 || peg.dataType != DATA_F32
            || qg.maxSizes[0] != static_cast<uint64_t>(prm->heads) * 128ULL
            || kg.maxSizes[0] != static_cast<uint64_t>(prm->kvheads) * 128ULL
            || kg.maxSizes[1] != L || peg.maxSizes[0] != 128 || peg.maxSizes[1] != L || L == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint64_t pa = static_cast<uint64_t>(prm->pad_align);
        uint64_t k_pad = ((L + pa - 1ULL) / pa) * pa;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = L;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0;
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, float(prm->heads * 128 - 1), true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& ia1 = out->inputTensorAccessPattern[1];
        std::memset(&ia1, 0, sizeof(TensorAccessPattern));
        ia1.allRequired = 0;
        ia1.fullyAccessedOnce = 1;
        ia1.mapping[0] = {0, 0.0f, 0.0f, float(prm->kvheads * 128 - 1), true};
        ia1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        for (int i = 2; i < 4; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        auto& ia4 = out->inputTensorAccessPattern[4];
        std::memset(&ia4, 0, sizeof(TensorAccessPattern));
        ia4.allRequired = 0;
        ia4.fullyAccessedOnce = 1;
        ia4.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        ia4.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0;
        o0.noRmwAccess = 1;
        o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        o0.mapping[2] = {0, 0.0f, 0.0f, float(prm->heads - 1), true};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.noRmwAccess = 1;
        o1.fullyWritten = 1;
        if (k_pad == L) {
            o1.allRequired = 0;
            o1.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
            o1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
            o1.mapping[2] = {0, 0.0f, 0.0f, float(prm->kvheads - 1), true};
        } else {
            o1.allRequired = 1;
        }
        uint32_t sp[] = {uint32_t(L), uint32_t(k_pad), uint32_t(prm->heads), uint32_t(prm->kvheads),
                         f2u(prm->eps), f2u(prm->q_scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 6;
        return copy_elf(out, krea2_gqa_qk_rope_fp8_start, krea2_gqa_qk_rope_fp8_end);
    }
    if (!std::strcmp(name, "comfy_krea2_gqa_v_quant_fp8")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const Krea2GqaVQuantParams*>(p->nodeParams.nodeParams);
        const auto& vg = p->inputTensors[0].geometry;
        const auto& vsg = p->inputTensors[1].geometry;
        uint64_t L = vg.maxSizes[1];
        if (!prm || prm->kvheads <= 0 || prm->chunks <= 0
            || vg.dims != 2 || vsg.dims != 2 || vg.dataType != DATA_BF16 || vsg.dataType != DATA_F32
            || vg.maxSizes[0] != static_cast<uint64_t>(prm->kvheads) * 128ULL
            || vsg.maxSizes[0] != 64 || vsg.maxSizes[1] != static_cast<uint64_t>(prm->kvheads) || L == 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint64_t k_pad = ((L + 255ULL) / 256ULL) * 256ULL;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(prm->kvheads) * static_cast<uint64_t>(prm->chunks);
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        set_all_required(out, 2, 1);
        out->outputTensorAccessPattern[0].fullyWritten = 1;
        uint32_t sp[] = {uint32_t(L), uint32_t(k_pad), uint32_t(prm->kvheads), uint32_t(prm->chunks)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, krea2_gqa_v_quant_fp8_start, krea2_gqa_v_quant_fp8_end);
    }
    if (!std::strcmp(name, "comfy_krea2_hnd_gate_quant_fp8")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const Krea2HndGateQuantParams*>(p->nodeParams.nodeParams);
        const auto& ag = p->inputTensors[0].geometry;
        const auto& gg = p->inputTensors[1].geometry;
        const auto& hg = p->inputTensors[2].geometry;
        const auto& sg = p->inputTensors[3].geometry;
        uint64_t rows = ag.maxSizes[1];
        if (!prm || prm->heads <= 0 || prm->heads > 48 || (prm->heads % 4) != 0
            || prm->kvheads <= 0 || (prm->heads % prm->kvheads) != 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint64_t dim = static_cast<uint64_t>(prm->heads) * 128ULL;
        if (ag.dims != 3 || ag.dataType != DATA_BF16 || ag.maxSizes[0] != 128
            || ag.maxSizes[2] != static_cast<uint64_t>(prm->heads) || rows == 0
            || gg.dims != 2 || gg.dataType != DATA_BF16 || gg.maxSizes[0] != dim || gg.maxSizes[1] != rows)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (prm->has_sum) {
            if (hg.dims != 2 || hg.dataType != DATA_F32 || hg.maxSizes[0] != 64
                || hg.maxSizes[1] != static_cast<uint64_t>(prm->kvheads))
                return GLUE_INCOMPATIBLE_INPUT_SIZE;
            if (sg.dims != 2 || sg.dataType != DATA_F32 || sg.maxSizes[0] < rows
                || sg.maxSizes[1] != static_cast<uint64_t>(prm->heads))
                return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0;
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        ia0.mapping[2] = {0, 0.0f, 0.0f, float(prm->heads - 1), true};
        auto& ia1 = out->inputTensorAccessPattern[1];
        std::memset(&ia1, 0, sizeof(TensorAccessPattern));
        ia1.allRequired = 0;
        ia1.fullyAccessedOnce = 1;
        ia1.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        ia1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        // Keep head_scales & sum_in allRequired=1 to preserve Synapse SRAM bundling with attn.wo.
        std::memset(&out->inputTensorAccessPattern[2], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[2].allRequired = 1;
        std::memset(&out->inputTensorAccessPattern[3], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[3].allRequired = 1;
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0;
        o0.noRmwAccess = 1;
        o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0;
        o1.noRmwAccess = 1;
        o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows), uint32_t(prm->heads), uint32_t(prm->kvheads), uint32_t(prm->has_sum)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, krea2_hnd_gate_quant_fp8_start, krea2_hnd_gate_quant_fp8_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
