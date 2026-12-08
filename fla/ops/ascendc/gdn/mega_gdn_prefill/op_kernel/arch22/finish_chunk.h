// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "prepare_activations.h"

namespace mega_gdn {
__aicore__ inline void GateChunk(GM_ADDR local, GM_ADDR predictions, GM_ADDR ep, GM_ADDR z, GM_ADDR gamma,
                                 GM_ADDR gated, GM_ADDR oq, GM_ADDR os, uint32_t chunk, uint32_t firstRow,
                                 uint32_t endRow, const BlockTiling &t, uint32_t packRows, uint32_t paddingRows = 0)
{
    constexpr uint32_t b = kChunkRows, d = kHeadDim;
    const uint32_t v = t.valueHeads, width = v * d;
    auto result = UbTensor<float>(0, width), pred = UbTensor<float>(16 * 1024, width);
    auto rounded = UbTensor<bfloat16_t>(30 * 1024, width);
    auto gate = UbTensor<float>(32 * 1024, width), tmp = UbTensor<float>(48 * 1024, width);
    auto pair = UbTensor<float>(64 * 1024, width), gain = UbTensor<float>(80 * 1024, d);
    auto factors = UbTensor<float>(82 * 1024, 2 * b * v);
    auto idx = UbTensor<uint32_t>(90 * 1024, v);
    auto scales = UbTensor<float>(91 * 1024, v), broadcast = UbTensor<float>(92 * 1024, 8 * v);
    auto bf = UbTensor<bfloat16_t>(96 * 1024, width);
    DataCopy(factors, GlobalView<float>(ep)[2 * chunk * v * b], 2 * v * b);
    DataCopy(bf, GlobalView<bfloat16_t>(gamma), d);
    WaitPipe<HardEvent::MTE2_V>();
    Cast(gain, bf, RoundMode::CAST_NONE, d);
    WaitPipe<HardEvent::V_MTE2>();
    for (uint32_t h = 0; h < v; ++h)
        idx.SetValue(h, h * 2 * b * 4);
    WaitPipe<HardEvent::S_V>();
    DataCopyParams heads{static_cast<uint16_t>(v), d / 8, (b - 1) * d / 8, 0};
    for (uint32_t r = firstRow; r < endRow; ++r) {
        uint32_t row = chunk * b + r - paddingRows;
        DataCopy(result, GlobalView<float>(local)[r * d], heads);
        DataCopy(pred, GlobalView<float>(predictions)[b * d + r * d],
                 DataCopyParams{static_cast<uint16_t>(v), d / 8, (2 * b - 1) * d / 8, 0});
        WaitPipe<HardEvent::MTE2_V>();
        Gather(scales, factors, idx, r * 4, v);
        PipeBarrier<PIPE_V>();
        RowProduct(pred, pred, scales, broadcast, v);
        Add(result, result, pred, width);
        PipeBarrier<PIPE_V>();
        Muls(result, result, 0.08838834764831845f, width);
        PipeBarrier<PIPE_V>();
        Cast(bf, result, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
        Cast(result, bf, RoundMode::CAST_NONE, width);
        WaitPipe<HardEvent::V_MTE2>();
        DataCopy(bf, GlobalView<bfloat16_t>(z)[row * width], width);
        WaitPipe<HardEvent::MTE2_V>();
        Cast(gate, bf, RoundMode::CAST_NONE, width);
        Mul(tmp, result, result, width);
        PipeBarrier<PIPE_V>();
        Add(pair, tmp, tmp[64], 64, v, {1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scales, pair, 64, v, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(scales, scales, 1.0f / d, v);
        PipeBarrier<PIPE_V>();
        Adds(scales, scales, t.eps, v);
        PipeBarrier<PIPE_V>();
        Sqrt(scales, scales, v);
        Duplicate(tmp, 1.0f, v);
        PipeBarrier<PIPE_V>();
        Div(scales, tmp, scales, v);
        PipeBarrier<PIPE_V>();
        RowProduct(result, result, scales, broadcast, v);
        ChannelProduct(result, result, gain, v);
        Muls(tmp, gate, -1.0f, width);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, width);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, width);
        PipeBarrier<PIPE_V>();
        Div(gate, gate, tmp, width);
        PipeBarrier<PIPE_V>();
        Mul(result, result, gate, width);
        PipeBarrier<PIPE_V>();
        Cast(rounded, result, RoundMode::CAST_RINT, width);
        if (t.quantMask & 4) {
            PipeBarrier<PIPE_V>();
            QuantizeRow(rounded, GlobalView<int8_t>(oq), GlobalView<float>(os), row, width, packRows);
        } else {
            WaitPipe<HardEvent::V_MTE3>();
            DataCopy(GlobalView<bfloat16_t>(gated)[row * width], rounded, width);
        }
        PipeBarrier<PIPE_ALL>();
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void GateTile(GM_ADDR ws, GM_ADDR z, const BlockTiling &t, uint32_t j, uint32_t h, uint32_t n,
                                uint32_t sub)
{
    constexpr uint32_t d = kHeadDim, b = kChunkRows, e = b * d, kb = 1024;
    uint32_t first = sub * 16;
    if (n <= first)
        return;
    uint32_t rows = n - first < 16 ? n - first : 16, sz = rows * d, v = t.valueHeads, width = v * d, tile = j * v + h;
    const auto &w = t.workspace;
    auto value = UbTensor<float>(16 * kb, 16 * d), pred = UbTensor<float>(24 * kb, 16 * d),
         gate = UbTensor<float>(32 * kb, 16 * d);
    auto tmp = UbTensor<float>(40 * kb, 16 * d), pair = UbTensor<float>(48 * kb, 16 * 64);
    auto bf = UbTensor<bfloat16_t>(56 * kb, 16 * d), zb = UbTensor<bfloat16_t>(60 * kb, 16 * d);
    auto gain = UbTensor<float>(113 * kb, d), sum = UbTensor<float>(65 * kb, 16), decay = UbTensor<float>(66 * kb, 16),
         bc = UbTensor<float>(68 * kb, 16 * 8);
    DataCopy(value, GlobalView<float>(ws + w.localOutput)[tile * e + first * d], sz);
    DataCopy(pred, GlobalView<float>(ws + w.predictions)[(2 * tile + 1) * e + first * d], sz);
    DataCopy(decay, GlobalView<float>(ws + w.decays)[2 * tile * b + first], 16);
    DataCopy(zb, GlobalView<bfloat16_t>(z)[(j * b + first) * width + h * d],
             DataCopyParams{uint16_t(rows), d / 16, uint16_t((width - d) / 16), 0});
    WaitPipe<HardEvent::MTE2_V>();
    Cast(gate, zb, RoundMode::CAST_NONE, sz);
    RowProduct(pred, pred, decay, bc, rows);
    Add(value, value, pred, sz);
    Muls(tmp, gate, -1.0f, sz);
    PipeBarrier<PIPE_V>();
    Muls(value, value, 0.08838834764831845f, sz);
    Exp(tmp, tmp, sz);
    PipeBarrier<PIPE_V>();
    Cast(bf, value, RoundMode::CAST_RINT, sz);
    Adds(tmp, tmp, 1.0f, sz);
    PipeBarrier<PIPE_V>();
    Div(gate, gate, tmp, sz);
    Cast(value, bf, RoundMode::CAST_NONE, sz);
    PipeBarrier<PIPE_V>();
    Mul(tmp, value, value, sz);
    PipeBarrier<PIPE_V>();
    Add(pair, tmp, tmp[64], 64, rows, {1, 1, 1, 8, 16, 16});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sum, pair, 64, rows, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Muls(sum, sum, 1.0f / d, rows);
    PipeBarrier<PIPE_V>();
    Adds(sum, sum, t.eps, rows);
    PipeBarrier<PIPE_V>();
    Sqrt(sum, sum, rows);
    Duplicate(tmp, 1.0f, rows);
    PipeBarrier<PIPE_V>();
    Div(sum, tmp, sum, rows);
    PipeBarrier<PIPE_V>();
    RowProduct(value, value, sum, bc, rows);
    ChannelProduct(value, value, gain, rows);
    Mul(value, value, gate, sz);
    PipeBarrier<PIPE_V>();
    Cast(bf, value, RoundMode::CAST_RINT, sz);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopy(GlobalView<bfloat16_t>(ws + w.gated)[(j * b + first) * width + h * d], bf,
             DataCopyParams{uint16_t(rows), d / 16, 0, uint16_t((width - d) / 16)});
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void GatePanels(GM_ADDR ws, GM_ADDR z, GM_ADDR gamma, const BlockTiling &t, uint32_t rows,
                                  uint32_t worker, uint32_t workers)
{
    auto bf = UbTensor<bfloat16_t>(112 * 1024, kHeadDim);
    auto gain = UbTensor<float>(113 * 1024, kHeadDim);
    DataCopy(bf, GlobalView<bfloat16_t>(gamma), kHeadDim);
    WaitPipe<HardEvent::MTE2_V>();
    Cast(gain, bf, RoundMode::CAST_NONE, kHeadDim);
    PipeBarrier<PIPE_V>();
    for (uint32_t task = worker; task < ((rows + 31) / 32) * t.valueHeads * 2; task += workers) {
        uint32_t j = task / (2 * t.valueHeads), h = task / 2 % t.valueHeads,
                 n = rows - j * 32 < 32 ? rows - j * 32 : 32;
        GateTile(ws, z, t, j, h, n, task % 2);
    }
}
} // namespace mega_gdn
