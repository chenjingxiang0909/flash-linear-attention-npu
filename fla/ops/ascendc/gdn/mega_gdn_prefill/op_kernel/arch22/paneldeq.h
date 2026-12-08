// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "prepare_activations.h"
namespace mega_gdn {
// Consume one physical channel panel from 32 successive token rows.
__aicore__ inline void PanelDequant(GM_ADDR accum, GM_ADDR token, GM_ADDR channel, GM_ADDR out, uint32_t rows,
                                    uint32_t width, uint32_t groups, uint32_t skip, uint32_t worker, uint32_t workers,
                                    uint32_t layoutWidth = 0)
{
    constexpr uint32_t panel = 256, b = 32;
    const uint32_t stride = width + skip * groups, groupWidth = width / groups, tiles = width / panel;
    auto ints = UbTensor<int32_t>(0, b * panel);
    auto f = UbTensor<float>(32 * 1024, b * panel);
    auto store = UbTensor<bfloat16_t>(64 * 1024, b * panel), bf = UbTensor<bfloat16_t>(80 * 1024, panel);
    auto gain = UbTensor<float>(81 * 1024, panel), scale = UbTensor<float>(82 * 1024, b),
         bc = UbTensor<float>(83 * 1024, b * 8);
    for (uint32_t job = worker; job < ((rows + b - 1) / b) * tiles; job += workers) {
        const uint32_t row = job / tiles * b, col = job % tiles * panel, src = col + (col / groupWidth + 1) * skip;
        const uint16_t count = rows - row < b ? rows - row : b;
        uint32_t loc = layoutWidth ? (row / 128) * 128 * stride + (src / layoutWidth) * 128 * layoutWidth +
                                         (row % 128) * layoutWidth + src % layoutWidth :
                                     row * stride + src;
        DataCopy(ints, GlobalView<int32_t>(accum)[loc],
                 DataCopyParams{count, panel / 8,
                                static_cast<uint16_t>(((layoutWidth ? layoutWidth : stride) - panel) / 8), 0});
        DataCopy(bf, GlobalView<bfloat16_t>(channel)[src], panel);
        DataCopyPad(scale, GlobalView<float>(token)[row],
                    DataCopyExtParams{1, static_cast<uint32_t>(count) * 4, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        WaitPipe<HardEvent::MTE2_V>();
        Cast(gain, bf, RoundMode::CAST_NONE, panel);
        Cast(f, ints, RoundMode::CAST_RINT, count * panel);
        Brcb(bc, scale, (count + 7) / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0; p < panel; p += 64)
            Mul(f[p], f[p], bc, 64, count, {1, 1, 0, panel / 8, panel / 8, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t p = 0; p < panel; p += 64)
            Mul(f[p], f[p], gain[p], 64, count, {1, 1, 1, panel / 8, panel / 8, 0});
        PipeBarrier<PIPE_V>();
        Cast(store, f, RoundMode::CAST_RINT, count * panel);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<bfloat16_t>(out)[row * width + col], store,
                 DataCopyParams{count, panel / 16, 0, static_cast<uint16_t>((width - panel) / 16)});
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace mega_gdn
