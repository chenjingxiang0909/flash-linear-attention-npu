// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#include "stable/boxed.h"
#include "stable/exec.h"

namespace {
using fla_npu_stable::stable::allocate_like;
using fla_npu_stable::stable::cstr;
using fla_npu_stable::stable::int_array;
using fla_npu_stable::stable::kAclFormatNd;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_out_tensor;
using fla_npu_stable::stable::optional_tensor;
using fla_npu_stable::stable::scalar;
using fla_npu_stable::stable::TensorArg;
using fla_npu_stable::stable::TensorMeta;
using torch::stable::Tensor;
constexpr const char *kMegaGdnLayoutNames[] = {"flat", "interleaved"};
constexpr const char* kSchemaMegaGdnPrefill =
    "npu_mega_gdn_prefill(Tensor x, "
    "Tensor qkvz_weight, Tensor? qkvz_scale, Tensor ba_weight, "
    "Tensor? ba_scale, Tensor conv_weight, Tensor a_log, Tensor dt_bias, Tensor gated_norm_weight, "
    "Tensor out_proj_weight, Tensor? out_proj_scale, Tensor(a!) conv_cache, Tensor(b!) ssm_cache, "
    "Tensor state_indices, Tensor has_initial_state, Tensor query_start_loc, int num_k_heads, "
    "int num_v_heads, int head_k_dim, int head_v_dim, int qkvz_layout, float eps, int stream) -> "
    "Tensor";

Tensor run_mega_gdn_prefill(Tensor x, Tensor qkvz_weight, std::optional<Tensor> qkvz_scale,
                            Tensor ba_weight, std::optional<Tensor> ba_scale,
                            Tensor conv_weight, Tensor a_log, Tensor dt_bias, Tensor gated_norm_weight,
                            Tensor out_proj_weight, std::optional<Tensor> out_proj_scale, Tensor conv_cache,
                            Tensor ssm_cache, Tensor state_indices, Tensor has_initial_state, Tensor query_start_loc,
                            int64_t num_k_heads, int64_t num_v_heads, int64_t head_k_dim, int64_t head_v_dim,
                            int64_t qkvz_layout, double eps, int64_t stream)
{
    // The public wrapper takes a stream-ordered copy of each index vector on CPU.
    // Nnopbase owns the matching device copy used by the MIX kernel.
    auto host_indices = [](const Tensor &input) {
        const auto meta = meta_of(input);
        if (meta.device_type != 0 || meta.scalar_type != 3 || meta.ndim != 1 || !meta.contiguous) {
            throw std::invalid_argument("state_indices and query_start_loc must be contiguous host int32 vectors");
        }
        const auto *first = static_cast<const int32_t *>(meta.data) + meta.storage_offset;
        return std::vector<int64_t>(first, first + meta.sizes[0]);
    };
    auto xMeta = meta_of(x);
    Tensor attention = allocate_like(xMeta);
    FLA_STABLE_EXEC("aclnnMegaGdnPrefill", xMeta, stream, TensorArg(xMeta, kAclFormatNd),
                    TensorArg(meta_of(qkvz_weight), kAclFormatNd), optional_tensor(qkvz_scale),
                    TensorArg(meta_of(ba_weight), kAclFormatNd), optional_tensor(ba_scale),
                    TensorArg(meta_of(conv_weight), kAclFormatNd), TensorArg(meta_of(a_log), kAclFormatNd),
                    TensorArg(meta_of(dt_bias), kAclFormatNd), TensorArg(meta_of(gated_norm_weight), kAclFormatNd),
                    TensorArg(meta_of(out_proj_weight), kAclFormatNd), optional_tensor(out_proj_scale),
                    TensorArg(meta_of(conv_cache), kAclFormatNd), TensorArg(meta_of(ssm_cache), kAclFormatNd),
                    int_array(host_indices(state_indices)), TensorArg(meta_of(has_initial_state), kAclFormatNd),
                    int_array(host_indices(query_start_loc)), scalar(num_k_heads), scalar(num_v_heads),
                    scalar(head_k_dim), scalar(head_v_dim), cstr(kMegaGdnLayoutNames, qkvz_layout),
                    scalar(static_cast<double>(eps)), nd_out_tensor(meta_of(attention)));
    return attention;
}
} // namespace
