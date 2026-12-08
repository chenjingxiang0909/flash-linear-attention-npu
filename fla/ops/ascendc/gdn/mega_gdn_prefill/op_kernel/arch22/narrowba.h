// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "projection.h"
#include "quantize.h"
namespace mega_gdn {
// Pack the 48 BA channels into two zN strips. The source weight uses the
// public [hidden, 48] layout. The second strip has 16 zero-padded columns.
__aicore__ inline void PackBA(GM_ADDR in, GM_ADDR out, uint32_t k, uint32_t n, uint32_t worker, uint32_t workers)
{
    constexpr uint32_t band = 32, mRows = 128;
    auto tmp = UbTensor<int8_t>(0, mRows * band);
    uint32_t nBands = (n + band - 1) / band, tiles = k / mRows;
    for (uint32_t task = worker; task < nBands * tiles; task += workers) {
        uint32_t col = task / tiles * band, row = task % tiles * mRows, num = n - col < band ? n - col : band;
        DataCopyPad(tmp, GlobalView<int8_t>(in)[row * n + col], DataCopyExtParams{mRows, num, n - num, 0, 0},
                    DataCopyPadExtParams<int8_t>{true, 0, static_cast<uint8_t>(band - num), 0});
        WaitPipe<HardEvent::MTE2_MTE3>();
        DataCopy(GlobalView<int8_t>(out)[col * k + row * band], tmp, mRows * band);
        WaitPipe<HardEvent::MTE3_MTE2>();
    }
}
template <typename I, typename O, typename L>
__aicore__ inline void BAProduct(GM_ADDR x, GM_ADDR B, GM_ADDR y, uint32_t m, uint32_t k, uint32_t n, L layout)
{
    using namespace Catlass;
    using R = layout::RowMajor;
    constexpr uint32_t M = 32, N = 64, K = 1024 / sizeof(I), K0 = 256 / sizeof(I);
    using Block = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<false>, GemmShape<M, N, K>, GemmShape<M, N, K0>,
                                         Gemm::GemmType<I, R>, Gemm::GemmType<I, L>, Gemm::GemmType<O, R>>;
    using Kernel = Gemm::Kernel::BasicMatmul<Block, void, Gemm::Block::GemmIdentityBlockSwizzle<1, 0>>;
    typename Kernel::Params pars{GemmCoord{m, n, k}, x, R{m, k}, B, layout, y, R{m, n}};
    Kernel{}(pars);
}
__aicore__ inline void NarrowBA(GM_ADDR x, GM_ADDR xq, GM_ADDR B, GM_ADDR packed, GM_ADDR y, uint32_t m, uint32_t k,
                                uint32_t n, bool quant)
{
    if (quant && n != 48) {
        ProjectRows<float>(x, xq, B, y, m, k, n, true);
        return;
    }
    if (quant)
        BAProduct<int8_t, int32_t>(xq, packed, y, m, k, n,
                                   Catlass::layout::zN::MakeLayout<int8_t>(k, (n + 31) / 32 * 32));
    else
        BAProduct<bfloat16_t, float>(x, B, y, m, k, n, Catlass::layout::ColumnMajor{k, n});
}
} // namespace mega_gdn
