// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "quantize.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/kernel/basic_matmul.hpp"
#include "catlass/layout/layout.hpp"

namespace mega_gdn {
// BF16 weights reside in [out,in], INT8 weights in [in,out]. LayoutB
// represents those two physical matrices directly without a transpose kernel.
template <typename Input, typename Output, typename LayoutB, uint32_t tileM = 128, uint32_t tileN = 256,
          typename LayoutA = Catlass::layout::RowMajor>
__aicore__ inline void Projection(GM_ADDR x, GM_ADDR weight, GM_ADDR y, uint32_t m, uint32_t n, uint32_t k)
{
    using namespace Catlass;
    using Row = layout::RowMajor;
    using Block =
        Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<false>,
                               GemmShape<tileM, tileN, (sizeof(Input) == 1 ? 512 : 256)>,
                               GemmShape<tileM, tileN, (sizeof(Input) == 1 ? 128 : 64)>, Gemm::GemmType<Input, LayoutA>,
                               Gemm::GemmType<Input, LayoutB>, Gemm::GemmType<Output, Row>>;
    using Kernel = Gemm::Kernel::BasicMatmul<Block, void, Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
    typename Kernel::Params params{GemmCoord{m, n, k},
                                   x,
                                   LayoutA::template MakeLayout<Input>(m, k),
                                   weight,
                                   LayoutB::template MakeLayout<Input>(k, n),
                                   y,
                                   Row{m, n}};
    Kernel{}(params);
}

template <class LB, uint32_t M = 128, uint32_t N = 256>
__aicore__ inline void ProjectOnSubset(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t m, uint32_t n, uint32_t k,
                                       uint32_t core, uint32_t cores, uint32_t panel = 0)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    using B = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<false>, GemmShape<M, N, 512>, GemmShape<M, N, 128>,
                                     Gemm::GemmType<int8_t, R>, Gemm::GemmType<int8_t, LB>, Gemm::GemmType<int32_t, R>>;
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0> schedule(GemmCoord{m, n, k}, MatrixCoord{M, N});
    Arch::Resource<Arch::AtlasA2> resource;
    B mm(resource);
    auto lhs = GlobalView<int8_t>(x), rhs = GlobalView<int8_t>(w);
    auto dst = GlobalView<int32_t>(y);
    R la{m, k}, lc{m, n};
    auto lb = LB::template MakeLayout<int8_t>(k, n);
    for (uint32_t i = core; i < schedule.GetCoreLoops(); i += cores) {
        auto tile = schedule.GetBlockCoord(i);
        auto shape = schedule.GetActualBlockShape(tile);
        uint32_t row = tile.m() * M, col = tile.n() * N;
        const uint32_t offset = panel ? row * n + (col / panel) * M * panel + (col % panel) : row * n + col;
        mm(lhs[row * k], la, rhs[lb.GetOffset(MatrixCoord{0U, col})], lb, dst[offset], R{m, panel ? panel : n}, shape);
    }
    PipeBarrier<PIPE_ALL>();
}
template <typename BfOutput = float>
__aicore__ inline void ProjectRows(GM_ADDR normalized, GM_ADDR quantized, GM_ADDR weight, GM_ADDR result, uint32_t rows,
                                   uint32_t inputs, uint32_t outputs, bool int8)
{
    if (int8) {
        Projection<int8_t, int32_t, Catlass::layout::RowMajor>(quantized, weight, result, rows, outputs, inputs);
    } else {
        Projection<bfloat16_t, BfOutput, Catlass::layout::ColumnMajor>(normalized, weight, result, rows, outputs,
                                                                       inputs);
    }
}
// The stable ABI takes ND weights. Pack once per invocation and reuse them for every window.
template <typename T>
__aicore__ inline void PackStrips(GM_ADDR src, GM_ADDR dst, uint32_t rows, uint32_t cols, uint32_t worker,
                                  uint32_t workers)
{
    constexpr uint32_t strip = 32 / sizeof(T), rowsPerTile = 512;
    const uint32_t groups = cols / strip, rowTiles = (rows + rowsPerTile - 1) / rowsPerTile;
    auto buffer = UbTensor<T>(0, rowsPerTile * strip);
    for (uint32_t task = worker; task < rowTiles * groups; task += workers) {
        const uint32_t group = task % groups, first = task / groups * rowsPerTile;
        const uint16_t count = rows - first < rowsPerTile ? rows - first : rowsPerTile;
        DataCopy(buffer, GlobalView<T>(src)[first * cols + group * strip],
                 DataCopyParams{count, 1, static_cast<uint16_t>(groups - 1), 0});
        WaitPipe<HardEvent::MTE2_MTE3>();
        DataCopy(GlobalView<T>(dst)[(group * rows + first) * strip], buffer, DataCopyParams{count, 1, 0, 0});
        WaitPipe<HardEvent::MTE3_MTE2>();
    }
}

__aicore__ inline void PackWeight(GM_ADDR src, GM_ADDR dst, uint32_t k, uint32_t n, bool int8, uint32_t worker,
                                  uint32_t workers)
{
    if (int8)
        PackStrips<int8_t>(src, dst, k, n, worker, workers);
    else
        PackStrips<bfloat16_t>(src, dst, n, k, worker, workers);
}

__aicore__ inline void PackedProjection(GM_ADDR x, GM_ADDR xq, GM_ADDR weight, GM_ADDR y, uint32_t m, uint32_t k,
                                        uint32_t n, bool int8)
{
    if (int8)
        Projection<int8_t, int32_t, Catlass::layout::zN, 256, 128>(xq, weight, y, m, n, k);
    else
        Projection<bfloat16_t, bfloat16_t, Catlass::layout::nZ>(x, weight, y, m, n, k);
}
// The 397B QKV and Z column groups meet on 256-column Cube boundaries.
// Write Z tiles directly to the next gate buffer while projecting QKV.
template <class WeightLayout = Catlass::layout::ColumnMajor>
__aicore__ inline void BfQkvZ(GM_ADDR input, GM_ADDR weights, GM_ADDR projection, GM_ADDR gate, uint32_t m, uint32_t k,
                              uint32_t n, uint32_t z, uint32_t groups)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    using C = WeightLayout;
    using B = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<false>, GemmShape<128, 256, 256>,
                                     GemmShape<128, 256, 64>, Gemm::GemmType<bfloat16_t, R>,
                                     Gemm::GemmType<bfloat16_t, C>, Gemm::GemmType<bfloat16_t, R>>;
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0> schedule(GemmCoord{m, n, k}, MatrixCoord{128U, 256U});
    Arch::Resource<Arch::AtlasA2> resource;
    B mm(resource);
    auto lhs = GlobalView<bfloat16_t>(input), rhs = GlobalView<bfloat16_t>(weights);
    auto raw = GlobalView<bfloat16_t>(projection), zg = GlobalView<bfloat16_t>(gate);
    R la{m, k};
    C lb = C::template MakeLayout<bfloat16_t>(k, n);
    uint32_t groupWidth = n / groups, zWidth = z / groups, skip = groupWidth - zWidth;
    for (uint32_t i = GetBlockIdx(); i < schedule.GetCoreLoops(); i += GetBlockNum()) {
        auto tile = schedule.GetBlockCoord(i);
        auto shape = schedule.GetActualBlockShape(tile);
        uint32_t row = tile.m() * 128, col = tile.n() * 256, lane = col % groupWidth;
        if (lane < skip)
            mm(lhs[row * k], la, rhs[lb.GetOffset(MatrixCoord{0U, col})], lb, raw[row * n + col], R{m, n}, shape);
        else
            mm(lhs[row * k], la, rhs[lb.GetOffset(MatrixCoord{0U, col})], lb,
               zg[row * z + (col / groupWidth) * zWidth + lane - skip], R{m, z}, shape);
    }
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void StreamProjection(GM_ADDR x, GM_ADDR xq, GM_ADDR w, GM_ADDR nz, GM_ADDR out, uint32_t rows,
                                        uint32_t k, uint32_t n, bool quant, bool packed, uint32_t panel = 0)
{
    if (panel) {
        ProjectOnSubset<Catlass::layout::RowMajor>(xq, w, out, rows, n, k, GetBlockIdx(), GetBlockNum(), panel);
        return;
    }
    if (packed)
        PackedProjection(x, xq, nz, out, rows, k, n, quant);
    else
        ProjectRows<bfloat16_t>(x, xq, w, out, rows, k, n, quant);
}
} // namespace mega_gdn
