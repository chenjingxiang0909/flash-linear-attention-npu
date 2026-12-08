// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "prepare_activations.h"
#include "../block_tiling.h"

namespace mega_gdn {
__aicore__ inline void StoreBfTile(GM_ADDR target, uint32_t offset, LocalTensor<float> value, uint32_t count)
{
    auto rounded = UbTensor<bfloat16_t>(120 * 1024, count);
    Cast(rounded, value, RoundMode::CAST_RINT, count);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopy(GlobalView<bfloat16_t>(target)[offset], rounded, count);
    WaitPipe<HardEvent::MTE3_V>();
}


__aicore__ inline void ChunkCoefficients(GM_ADDR gram, GM_ADDR logDecay, GM_ADDR beta, GM_ADDR coeff, GM_ADDR ep,
                                         uint32_t rows, uint32_t k, uint32_t v, uint32_t worker, uint32_t workers,
                                         GM_ADDR qkv, GM_ADDR weighted, ChunkRows map = {})
{
    constexpr uint32_t b = kChunkRows;
    auto kk = UbTensor<float>(0, b * b), qk = UbTensor<float>(4096, b * b);
    auto a = UbTensor<float>(12288, b * b);
    auto prefix = UbTensor<float>(24576, b), negative = UbTensor<float>(24704, b);
    auto factors = UbTensor<float>(24832, 2 * b);
    auto matrixDecay = UbTensor<float>(40 * 1024, b * b);
    auto prefixBlocks = UbTensor<float>(44 * 1024, 8 * b);
    auto betaBlocks = UbTensor<float>(45 * 1024, 8 * b);
    auto headBeta = UbTensor<float>(46 * 1024, b);
    auto transpose = UbTensor<uint32_t>(32768, b * b);
    auto lower = UbTensor<float>(53 * 1024, b * b);

    auto identity = UbTensor<float>(172 * 1024, b * b);
    Duplicate(identity, 0.0f, b * b);
    WaitPipe<HardEvent::V_S>();
    for (uint32_t row = 0; row < b; ++row)
        identity.SetValue(row * b + row, 1.0f);
    WaitPipe<HardEvent::S_V>();
    Duplicate(lower, 0.0f, b * b);
    for (uint32_t r = 0; r < b; ++r) {
        Duplicate(lower[r * b], 1.0f, r + 1);
    }
    for (uint32_t col = 0; col < b; ++col)
        transpose.SetValue(col, col * b * sizeof(float));
    WaitPipe<HardEvent::S_V>();
    for (uint32_t row = 1; row < b; ++row) {
        Adds(transpose[row * b].ReinterpretCast<int32_t>(), transpose.ReinterpretCast<int32_t>(),
             static_cast<int32_t>(row * sizeof(float)), b);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t task = worker; task < ((rows + b - 1) / b) * v; task += workers) {
        uint32_t chunk = task / v, head = task % v, keyHead = head / (v / k);
        uint32_t valid = map.Valid(chunk * b, rows);
        uint32_t gramOffset = 2 * (chunk * k + keyHead) * b * b;
        DataCopy(kk, GlobalView<float>(gram)[gramOffset], b * b);
        DataCopy(qk, GlobalView<float>(gram)[gramOffset + b * b], b * b);
        DataCopy(prefix, GlobalView<float>(logDecay)[task * b], b);
        DataCopy(headBeta, GlobalView<float>(beta)[task * b], b);
        WaitPipe<HardEvent::MTE2_V>();
        Muls(headBeta, headBeta, -1.0f, valid);
        WaitPipe<HardEvent::MTE2_S>();
        const float sum = prefix.GetValue(valid - 1);
        Duplicate(factors, 0.0f, 2 * b);
        Muls(negative, prefix, -1.0f, valid);
        PipeBarrier<PIPE_V>();
        Exp(factors, prefix, valid);
        Adds(factors[b], negative, sum, valid);
        PipeBarrier<PIPE_V>();
        Exp(factors[b], factors[b], valid);
        Brcb(prefixBlocks, prefix, b / 8, {1, 8});
        Brcb(betaBlocks, headBeta, b / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(matrixDecay, prefixBlocks, prefix, b, valid, {1, 0, 1, 4, 1, 0});
        PipeBarrier<PIPE_V>();
        // Only lower entries are consumed; cap the exponent on the other side.
        Mins(matrixDecay, matrixDecay, 0.0f, b * valid);
        PipeBarrier<PIPE_V>();
        Exp(matrixDecay, matrixDecay, b * valid);
        PipeBarrier<PIPE_V>();
        Mul(qk, qk, matrixDecay, b * valid);
        Mul(matrixDecay, matrixDecay, betaBlocks, b, valid, {1, 1, 0, 4, 4, 1});
        PipeBarrier<PIPE_V>();
        Mul(kk, kk, matrixDecay, b * valid);
        PipeBarrier<PIPE_V>();
        Mul(a, qk, lower, b * b);
        PipeBarrier<PIPE_V>();
        Gather(qk, kk, transpose, 0, b * b);
        WaitPipe<HardEvent::V_MTE3>();
        auto inverse = UbTensor<float>(128 * 1024, b * b), cols = UbTensor<float>(136 * 1024, b * b * 8);
        Adds(inverse, identity, 0.0f, b * b);
        Brcb(cols, qk, b * b / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 1; i < valid; ++i) {
            MulAddDst(inverse[i * b], inverse[(i - 1) * b], cols[((i - 1) * b + i) * 8], b, valid - i,
                      {1, 1, 0, 4, 0, 1});
            PipeBarrier<PIPE_V>();
        }
        StoreBfTile(coeff, task * b * b, inverse, b * b);
        DataCopy(GlobalView<float>(ep)[2 * task * b], factors, 2 * b);
        auto src = UbTensor<bfloat16_t>(64 * 1024, b * kHeadDim);
        auto key = UbTensor<float>(80 * 1024, b * kHeadDim), bc = UbTensor<float>(100 * 1024, 8 * b);
        const uint32_t size = valid * kHeadDim;
        auto w = weighted + 2 * chunk * v * b * (b + kHeadDim);
        const uint32_t c = (2 * k + v) * kHeadDim;
        DataCopy(src, GlobalView<bfloat16_t>(qkv)[chunk * b * c + 2 * keyHead * b * kHeadDim], size);
        WaitPipe<HardEvent::MTE2_V>();
        Cast(key, src, RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        RowProduct(key, key, factors[b], bc, valid);
        StoreBfTile(w + 2 * v * b * b, head * b * kHeadDim, key, size);
        StoreBfTile(w, head * b * b, a, b * b);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace mega_gdn
