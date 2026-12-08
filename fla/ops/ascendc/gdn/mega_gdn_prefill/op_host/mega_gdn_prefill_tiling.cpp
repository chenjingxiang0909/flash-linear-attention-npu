// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "workspace.h"

namespace optiling {
namespace {
using namespace mega_gdn;
enum InputId : unsigned {
    X,
    QKVZ,
    QKVZ_SCALE,
    BA,
    BA_SCALE,
    CONV_WEIGHT,
    A_LOG,
    DT_BIAS,
    GATED_NORM,
    OUT,
    OUT_SCALE,
    CONV_CACHE,
    SSM_CACHE,
    SLOTS,
    INITIAL,
    OFFSETS
};
constexpr const char *names[] = {"x",
                                 "qkvz_weight",
                                 "qkvz_scale",
                                 "ba_weight",
                                 "ba_scale",
                                 "conv_weight",
                                 "a_log",
                                 "dt_bias",
                                 "gated_norm_weight",
                                 "out_proj_weight",
                                 "out_proj_scale",
                                 "conv_cache",
                                 "ssm_cache",
                                 "state_indices",
                                 "has_initial_state",
                                 "query_start_loc"};

bool Check(gert::TilingContext *ctx, InputId id, ge::DataType dtype, std::initializer_list<int64_t> dims)
{
    const auto *desc = ctx->GetOptionalInputDesc(id);
    const auto *shape = ctx->GetOptionalInputShape(id);
    if (!desc || !shape || desc->GetDataType() != dtype || desc->GetStorageFormat() != ge::FORMAT_ND ||
        shape->GetStorageShape().GetDimNum() != dims.size()) {
        OP_LOGE(ctx->GetNodeName(), "%s: missing or invalid dtype, format or rank", names[id]);
        return false;
    }
    size_t axis = 0;
    for (const auto expected : dims) {
        const auto value = shape->GetStorageShape().GetDim(axis++);
        if (value <= 0 || (expected >= 0 && value != expected)) {
            OP_LOGE(ctx->GetNodeName(), "%s: invalid extent at axis %zu", names[id], axis - 1);
            return false;
        }
    }
    return true;
}

bool CheckProjection(gert::TilingContext *ctx, InputId weight, InputId scale, int64_t i, int64_t j, uint32_t bit,
                     uint32_t &quantMask)
{
    const auto *desc = ctx->GetOptionalInputDesc(weight);
    if (desc && desc->GetDataType() == ge::DT_INT8) {
        quantMask |= 1u << bit;
        return Check(ctx, weight, ge::DT_INT8, {i, j}) && Check(ctx, scale, ge::DT_BF16, {j});
    }
    return Check(ctx, weight, ge::DT_BF16, {j, i});
}

bool CheckRequests(gert::TilingContext *ctx, int64_t requests, int64_t slots, int64_t tokens)
{
    const auto *si = ctx->GetOptionalInputTensor(SLOTS);
    const auto *qs = ctx->GetOptionalInputTensor(OFFSETS);
    const auto *indices =
        si && gert::TensorPlacementUtils::IsOnHost(si->GetPlacement()) ? si->GetData<int64_t>() : nullptr;
    const auto *starts =
        qs && gert::TensorPlacementUtils::IsOnHost(qs->GetPlacement()) ? qs->GetData<int64_t>() : nullptr;
    if (!indices || !starts) {
        OP_LOGE(ctx->GetNodeName(), "state_indices and query_start_loc require host-readable values");
        return false;
    }
    if (starts[0] != 0 || starts[requests] != tokens) {
        OP_LOGE(ctx->GetNodeName(), "query_start_loc must start at 0 and end at S");
        return false;
    }
    std::unordered_set<int64_t> selected;
    for (int64_t n = 0; n < requests; ++n) {
        if (starts[n] >= starts[n + 1]) {
            OP_LOGE(ctx->GetNodeName(), "query_start_loc must strictly increase at request %ld", n);
            return false;
        }
        if (indices[n] < 0 || indices[n] >= slots || !selected.insert(indices[n]).second) {
            OP_LOGE(ctx->GetNodeName(), "state_indices must contain distinct valid slots at request %ld", n);
            return false;
        }
    }
    return true;
}

ge::graphStatus Tile(gert::TilingContext *ctx)
{
    if (!ctx || !ctx->GetAttrs() || !ctx->GetPlatformInfo())
        return ge::GRAPH_FAILED;
    auto *data = ctx->GetTilingData<BlockTiling>();
    auto *workspace = ctx->GetWorkspaceSizes(1);
    if (!data || !workspace)
        return ge::GRAPH_FAILED;
    if (!Check(ctx, X, ge::DT_BF16, {-1, -1}) || !Check(ctx, CONV_CACHE, ge::DT_BF16, {-1, -1, -1}) ||
        !Check(ctx, SLOTS, ge::DT_INT64, {-1}))
        return ge::GRAPH_FAILED;

    const auto &x = ctx->GetOptionalInputShape(X)->GetStorageShape();
    const auto &cache = ctx->GetOptionalInputShape(CONV_CACHE)->GetStorageShape();
    const auto s = x.GetDim(0), h = x.GetDim(1), m = cache.GetDim(0), length = cache.GetDim(1);
    const auto n = ctx->GetOptionalInputShape(SLOTS)->GetStorageShape().GetDim(0);
    auto attrs = ctx->GetAttrs();
    auto kPtr = attrs->GetInt(0), vPtr = attrs->GetInt(1), dk = attrs->GetInt(2), dv = attrs->GetInt(3);
    auto layout = attrs->GetStr(4);
    auto eps = attrs->GetFloat(5);
    if (!kPtr || !vPtr || !dk || !dv || *dk != kHeadDim || *dv != kHeadDim) {
        OP_LOGE(ctx->GetNodeName(), "num_k_heads and num_v_heads required, head_k_dim and head_v_dim must be 128");
        return ge::GRAPH_FAILED;
    }
    const auto k = *kPtr, v = *vPtr;
    if (!((h == 2048 && k == 16 && v == 32) || (h == 4096 && k == 2 && v == 8) || (h == 5120 && k == 8 && v == 24))) {
        OP_LOGE(ctx->GetNodeName(), "unsupported (hidden_size,num_k_heads,num_v_heads)=(%ld,%ld,%ld)", h, k, v);
        return ge::GRAPH_FAILED;
    }
    if (!layout || (std::strcmp(layout, "flat") && std::strcmp(layout, "interleaved")) || !eps ||
        !std::isfinite(*eps) || *eps <= 0) {
        OP_LOGE(ctx->GetNodeName(), "qkvz_layout must be flat or interleaved and eps must be finite and positive");
        return ge::GRAPH_FAILED;
    }
    if (s > std::numeric_limits<int32_t>::max() || n > s || n > m || length < 3) {
        OP_LOGE(ctx->GetNodeName(), "require INT32-addressable S, N <= min(S,M), conv_cache length >= 3");
        return ge::GRAPH_FAILED;
    }
    {
        const auto *desc = ctx->GetOutputDesc(0);
        const auto *shape = ctx->GetOutputShape(0);
        if (!desc || !shape || desc->GetDataType() != ge::DT_BF16 || desc->GetStorageFormat() != ge::FORMAT_ND ||
            shape->GetStorageShape().GetDimNum() != 2 || shape->GetStorageShape().GetDim(0) != s ||
            shape->GetStorageShape().GetDim(1) != h) {
            OP_LOGE(ctx->GetNodeName(), "attention_out must have BF16 ND shape [S,H]");
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t z = v * kHeadDim, c = (2 * k + v) * kHeadDim;
    uint32_t mask = 0;
    if (!CheckProjection(ctx, QKVZ, QKVZ_SCALE, h, c + z, 0, mask) ||
        !CheckProjection(ctx, BA, BA_SCALE, h, 2 * v, 1, mask) ||
        !CheckProjection(ctx, OUT, OUT_SCALE, z, h, 2, mask) || !Check(ctx, CONV_WEIGHT, ge::DT_BF16, {4, c}) ||
        !Check(ctx, A_LOG, ge::DT_FLOAT, {v}) || !Check(ctx, DT_BIAS, ge::DT_FLOAT, {v}) ||
        !Check(ctx, GATED_NORM, ge::DT_BF16, {kHeadDim}) || !Check(ctx, CONV_CACHE, ge::DT_BF16, {m, length, c}) ||
        !Check(ctx, SSM_CACHE, ge::DT_FLOAT, {m, v, kHeadDim, kHeadDim}) || !Check(ctx, INITIAL, ge::DT_BOOL, {n}) ||
        !Check(ctx, OFFSETS, ge::DT_INT64, {n + 1}) || !CheckRequests(ctx, n, m, s))
        return ge::GRAPH_FAILED;
    const platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const auto cores = std::min(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2);
    if (!cores || platform.GetCurNpuArch() != NpuArch::DAV_2201) {
        OP_LOGE(ctx->GetNodeName(), "MegaGdnPrefill requires A2/A3 mixed Cube/Vector cores");
        return ge::GRAPH_FAILED;
    }
    uint32_t windowRows = 0;
    if (v == 24 && (mask == 0 || mask == 7) && n == 2 && cores <= 32) {
        const auto *starts = ctx->GetOptionalInputTensor(OFFSETS)->GetData<int64_t>();
        const int64_t longest = std::max(starts[1], s - starts[1]);
        windowRows = static_cast<uint32_t>(std::min<int64_t>(longest, kWindowRows));
    }
    uint32_t tailPadding = 0;
    if (v == 24 && mask == 7 && n >= 3 && cores <= 32 && s >= 1024) {
        // At most one partial chunk per active request can occur in a window.
        const uint32_t maxPadding = static_cast<uint32_t>(std::min<int64_t>(n, kMaxBatchRequests)) * (kChunkRows - 1);
        const auto *starts = ctx->GetOptionalInputTensor(OFFSETS)->GetData<int64_t>();
        for (int64_t i = 0; i < n && tailPadding < maxPadding; ++i) {
            const uint32_t rows = static_cast<uint32_t>(starts[i + 1] - starts[i]);
            tailPadding += (kChunkRows - rows % kChunkRows) % kChunkRows;
        }
        tailPadding = std::min(tailPadding, maxPadding);
    }
    *data = {MakeWorkspace(h, k, v, static_cast<uint32_t>(s), windowRows, tailPadding),
             static_cast<uint64_t>(m),
             static_cast<uint64_t>(length),
             static_cast<uint32_t>(s),
             static_cast<uint32_t>(n),
             static_cast<uint32_t>(h),
             static_cast<uint32_t>(k),
             static_cast<uint32_t>(v),
             cores,
             static_cast<uint32_t>(std::strcmp(layout, "flat") != 0),
             mask,
             *eps};
    *workspace = platform.GetLibApiWorkSpaceSize() + data->workspace.bytes;
    ctx->SetBlockDim(cores);
    ctx->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(MegaGdnPrefill).Tiling(Tile).TilingInputsDataDependency({SLOTS, OFFSETS});
} // namespace optiling
