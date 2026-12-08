// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "kernel_operator.h"

namespace mega_gdn {
using namespace AscendC;

template <HardEvent event>
__aicore__ inline void WaitPipe()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <typename T>
__aicore__ inline LocalTensor<T> UbTensor(uint32_t offset, uint32_t length)
{
    return LocalTensor<T>(TPosition::VECCALC, offset, length);
}

template <typename T>
__aicore__ inline GlobalTensor<T> GlobalView(GM_ADDR address)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    return tensor;
}

// BF16 positive row maxima have 128 possible significands. Entries give
// the FP32 scale and a multiplier that reproduces round-to-nearest-even
// for every BF16 input, including the half-maximum (63.5) midpoint.
struct QuantMultiplier {
    uint32_t scale, reciprocal;
};
__aicore__ inline QuantMultiplier QuantBits(uint32_t mantissa)
{
    constexpr QuantMultiplier lut[128] = {
        {0x3c010204U, 0x42fe0000U}, {0x3c020408U, 0x42fc07f0U}, {0x3c03060cU, 0x42fa17a2U}, {0x3c040810U, 0x42f82ee7U},
        {0x3c050a14U, 0x42f64d94U}, {0x3c060c18U, 0x42f4737dU}, {0x3c070e1cU, 0x42f2a07bU}, {0x3c081020U, 0x42f0d463U},
        {0x3c091224U, 0x42ef0f10U}, {0x3c0a1428U, 0x42ed505aU}, {0x3c0b162cU, 0x42eb981eU}, {0x3c0c1830U, 0x42e9e638U},
        {0x3c0d1a34U, 0x42e83a84U}, {0x3c0e1c38U, 0x42e694e2U}, {0x3c0f1e3cU, 0x42e4f530U}, {0x3c102041U, 0x42e35b4cU},
        {0x3c112245U, 0x42e1c71bU}, {0x3c122449U, 0x42e0387eU}, {0x3c13264dU, 0x42deaf57U}, {0x3c142851U, 0x42dd2b89U},
        {0x3c152a55U, 0x42dbacf8U}, {0x3c162c59U, 0x42da338aU}, {0x3c172e5dU, 0x42d8bf26U}, {0x3c183061U, 0x42d74fafU},
        {0x3c193265U, 0x42d5e50eU}, {0x3c1a3469U, 0x42d47f2aU}, {0x3c1b366dU, 0x42d31decU}, {0x3c1c3871U, 0x42d1c13dU},
        {0x3c1d3a75U, 0x42d06907U}, {0x3c1e3c79U, 0x42cf1533U}, {0x3c1f3e7dU, 0x42cdc5acU}, {0x3c204081U, 0x42cc7a5dU},
        {0x3c214285U, 0x42cb3333U}, {0x3c224489U, 0x42c9f01aU}, {0x3c23468dU, 0x42c8b0fdU}, {0x3c244891U, 0x42c775cbU},
        {0x3c254a95U, 0x42c63e71U}, {0x3c264c99U, 0x42c50addU}, {0x3c274e9dU, 0x42c3dafdU}, {0x3c2850a1U, 0x42c2aec1U},
        {0x3c2952a5U, 0x42c18619U}, {0x3c2a54a9U, 0x42c060f3U}, {0x3c2b56adU, 0x42bf3f40U}, {0x3c2c58b1U, 0x42be20f0U},
        {0x3c2d5ab5U, 0x42bd05f5U}, {0x3c2e5cb9U, 0x42bbee3fU}, {0x3c2f5ebdU, 0x42bad9c0U}, {0x3c3060c2U, 0x42b9c868U},
        {0x3c3162c6U, 0x42b8ba2eU}, {0x3c3264caU, 0x42b7af01U}, {0x3c3366ceU, 0x42b6a6d4U}, {0x3c3468d2U, 0x42b5a19bU},
        {0x3c356ad6U, 0x42b49f4aU}, {0x3c366cdaU, 0x42b39fd3U}, {0x3c376edeU, 0x42b2a32aU}, {0x3c3870e2U, 0x42b1a945U},
        {0x3c3972e6U, 0x42b0b216U}, {0x3c3a74eaU, 0x42afbd94U}, {0x3c3b76eeU, 0x42aecbb3U}, {0x3c3c78f2U, 0x42addc68U},
        {0x3c3d7af6U, 0x42acefa9U}, {0x3c3e7cfaU, 0x42ac056bU}, {0x3c3f7efeU, 0x42ab1da5U}, {0x3c408102U, 0x42aa384bU},
        {0x3c418306U, 0x42a95555U}, {0x3c42850aU, 0x42a874baU}, {0x3c43870eU, 0x42a7966fU}, {0x3c448912U, 0x42a6ba6cU},
        {0x3c458b16U, 0x42a5e0a7U}, {0x3c468d1aU, 0x42a50919U}, {0x3c478f1eU, 0x42a433b8U}, {0x3c489122U, 0x42a3607cU},
        {0x3c499326U, 0x42a28f5cU}, {0x3c4a952aU, 0x42a1c052U}, {0x3c4b972eU, 0x42a0f354U}, {0x3c4c9932U, 0x42a0285bU},
        {0x3c4d9b36U, 0x429f5f60U}, {0x3c4e9d3aU, 0x429e985aU}, {0x3c4f9f3eU, 0x429dd343U}, {0x3c50a143U, 0x429d1013U},
        {0x3c51a347U, 0x429c4ec4U}, {0x3c52a54bU, 0x429b8f4fU}, {0x3c53a74fU, 0x429ad1adU}, {0x3c54a953U, 0x429a15d7U},
        {0x3c55ab57U, 0x42995bc6U}, {0x3c56ad5bU, 0x4298a375U}, {0x3c57af5fU, 0x4297ecdcU}, {0x3c58b163U, 0x429737f7U},
        {0x3c59b367U, 0x429684beU}, {0x3c5ab56bU, 0x4295d32cU}, {0x3c5bb76fU, 0x4295233bU}, {0x3c5cb973U, 0x429474e5U},
        {0x3c5dbb77U, 0x4293c825U}, {0x3c5ebd7bU, 0x42931cf6U}, {0x3c5fbf7fU, 0x42927351U}, {0x3c60c183U, 0x4291cb32U},
        {0x3c61c387U, 0x42912492U}, {0x3c62c58bU, 0x42907f6fU}, {0x3c63c78fU, 0x428fdbc1U}, {0x3c64c993U, 0x428f3984U},
        {0x3c65cb97U, 0x428e98b4U}, {0x3c66cd9bU, 0x428df94bU}, {0x3c67cf9fU, 0x428d5b45U}, {0x3c68d1a3U, 0x428cbe9eU},
        {0x3c69d3a7U, 0x428c2350U}, {0x3c6ad5abU, 0x428b8957U}, {0x3c6bd7afU, 0x428af0afU}, {0x3c6cd9b3U, 0x428a5954U},
        {0x3c6ddbb7U, 0x4289c341U}, {0x3c6eddbbU, 0x42892e73U}, {0x3c6fdfbfU, 0x42889ae4U}, {0x3c70e1c4U, 0x42880892U},
        {0x3c71e3c8U, 0x42877778U}, {0x3c72e5ccU, 0x4286e792U}, {0x3c73e7d0U, 0x428658dcU}, {0x3c74e9d4U, 0x4285cb53U},
        {0x3c75ebd8U, 0x42853ef4U}, {0x3c76eddcU, 0x4284b3b9U}, {0x3c77efe0U, 0x428429a0U}, {0x3c78f1e4U, 0x4283a0a6U},
        {0x3c79f3e8U, 0x428318c6U}, {0x3c7af5ecU, 0x428291feU}, {0x3c7bf7f0U, 0x42820c4aU}, {0x3c7cf9f4U, 0x428187a6U},
        {0x3c7dfbf8U, 0x42810410U}, {0x3c7efdfcU, 0x42808185U}, {0x3c800000U, 0x42800000U}, {0x3c808102U, 0x427efeffU}};
    return lut[mantissa];
}
// Split both FP32 factors before recovering the division residual. The BF16
// high limbs multiply exactly in FP32, including at a quantization midpoint.
__aicore__ inline void DivideRow(LocalTensor<float> numerator, LocalTensor<float> quotient,
                                 LocalTensor<float> denominator, float divisor, uint32_t count)
{
    auto hi = UbTensor<float>(124 * 1024, count);
    auto lo = UbTensor<float>(144 * 1024, count);
    auto rounded = UbTensor<bfloat16_t>(164 * 1024, count);
    Duplicate(denominator, divisor, count);
    PipeBarrier<PIPE_V>();
    Cast(rounded, denominator, RoundMode::CAST_RINT, 1);
    PipeBarrier<PIPE_V>();
    Cast(hi, rounded, RoundMode::CAST_NONE, 1);
    WaitPipe<HardEvent::V_S>();
    const float dHi = hi.GetValue(0);
    const float dLo = divisor - dHi;
    Div(quotient, numerator, denominator, count);
    PipeBarrier<PIPE_V>();
    Cast(rounded, quotient, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(hi, rounded, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Sub(lo, quotient, hi, count);
    PipeBarrier<PIPE_V>();
    Axpy(numerator, hi, -dHi, count);
    PipeBarrier<PIPE_V>();
    Axpy(numerator, hi, -dLo, count);
    PipeBarrier<PIPE_V>();
    Axpy(numerator, lo, -dHi, count);
    PipeBarrier<PIPE_V>();
    Axpy(numerator, lo, -dLo, count);
    PipeBarrier<PIPE_V>();
    Div(numerator, numerator, denominator, count);
    PipeBarrier<PIPE_V>();
    Add(quotient, quotient, numerator, count);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void QuantizeRow(LocalTensor<bfloat16_t> normalized, GlobalTensor<int8_t> output,
                                   GlobalTensor<float> scales, uint32_t row, uint32_t width, uint32_t packedRows = 0)
{
    auto values = UbTensor<float>(40 * 1024, width);
    auto work = UbTensor<float>(60 * 1024, width);
    auto partial = UbTensor<float>(100 * 1024, 128);
    auto peak = partial[96];
    const uint32_t groups = width / 64;
    Cast(values, normalized, RoundMode::CAST_NONE, width);
    PipeBarrier<PIPE_V>();
    Abs(work, values, width);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(partial, work, 64, groups, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    if (groups > 64) {
        WholeReduceMax(work, partial, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(work[8], partial[64], groups - 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(peak, work, work[8], 1);
    } else {
        WholeReduceMax(peak, partial, groups, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    PipeBarrier<PIPE_V>();
    Maxs(peak, peak, 1.0e-12f, 1);
    PipeBarrier<PIPE_V>();
    auto denominator = UbTensor<float>(104 * 1024, width);
    auto scaleUb = partial[104];
    WaitPipe<HardEvent::V_S>();
    uint32_t peakBits = peak.ReinterpretCast<uint32_t>().GetValue(0);
    uint32_t exponent = peakBits >> 23;
    if (peakBits > 0x2b8cbcccU && exponent < 255) {
        QuantMultiplier q = QuantBits((peakBits >> 16) & 127);
        uint32_t shift = (exponent - 127U) << 23;
        union {
            uint32_t bits;
            float value;
        } reciprocal{q.reciprocal - shift};
        scaleUb.ReinterpretCast<uint32_t>().SetValue(0, q.scale + shift);
        WaitPipe<HardEvent::S_MTE3>();
        Muls(work, values, reciprocal.value, width);
        PipeBarrier<PIPE_V>();
    } else {
        DivideRow(peak, scaleUb, denominator, 127.0f, 1);
        WaitPipe<HardEvent::V_S>();
        DivideRow(values, work, denominator, scaleUb.GetValue(0), width);
    }
    auto fp16 = values.ReinterpretCast<half>();
    auto packed = UbTensor<int8_t>(0, width);
    Cast(fp16, work, RoundMode::CAST_ODD, width);
    PipeBarrier<PIPE_V>();
    Cast(packed, fp16, RoundMode::CAST_RINT, width);
    WaitPipe<HardEvent::V_MTE3>();
    if (packedRows)
        DataCopy(output[row * 32], packed, DataCopyParams{uint16_t(width / 32), 1, 0, uint16_t(packedRows - 1)});
    else
        DataCopy(output[static_cast<uint64_t>(row) * width], packed, width);
    DataCopyPad(scales[row], scaleUb, DataCopyExtParams{1, sizeof(float), 0, 0, 0});
    WaitPipe<HardEvent::MTE3_V>();
    WaitPipe<HardEvent::MTE3_MTE2>();
}

__aicore__ inline void QuantizeInput(GM_ADDR input, GM_ADDR quantized, GM_ADDR scales, uint32_t rows, uint32_t width,
                                     uint32_t worker, uint32_t workers)
{
    constexpr uint32_t batch = 3;
    auto raw = UbTensor<bfloat16_t>(0, batch * width);
    auto values = UbTensor<float>(32 * 1024, batch * width), work = UbTensor<float>(96 * 1024, batch * width);
    auto partial = UbTensor<float>(158 * 1024, 256), peak = UbTensor<float>(160 * 1024, 24);
    auto scale = UbTensor<float>(161 * 1024, 8), spill = UbTensor<float>(162 * 1024, 24);
    uint32_t blocks = width / 64;
    for (uint32_t first = worker * batch; first < rows; first += workers * batch) {
        uint32_t n = rows - first < batch ? rows - first : batch, length = n * width;
        DataCopy(raw, GlobalView<bfloat16_t>(input)[first * width], length);
        WaitPipe<HardEvent::MTE2_V>();
        Cast(values, raw, RoundMode::CAST_NONE, length);
        PipeBarrier<PIPE_V>();
        Abs(work, values, length);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(partial, work, 64, n * blocks, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < n; ++i) {
            auto p = partial[i * blocks];
            WholeReduceMax(peak[i * 8], p, blocks > 64 ? 64 : blocks, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            if (blocks > 64)
                WholeReduceMax(spill[i * 8], p[64], blocks - 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
        if (blocks > 64) {
            PipeBarrier<PIPE_V>();
            Max(peak, peak, spill, n * 8);
        }
        WaitPipe<HardEvent::V_S>();
        uint32_t encoded[batch];
        bool regular = true;
        for (uint32_t i = 0; i < n; ++i) {
            encoded[i] = peak.ReinterpretCast<uint32_t>().GetValue(i * 8);
            regular &= encoded[i] > 0x2b8cbcccU && (encoded[i] >> 23) < 255;
        }
        if (!regular) {
            PipeBarrier<PIPE_ALL>();
            for (uint32_t i = 0; i < n; ++i) {
                auto row = UbTensor<bfloat16_t>(30 * 1024, width);
                DataCopy(row, GlobalView<bfloat16_t>(input)[(first + i) * width], width);
                WaitPipe<HardEvent::MTE2_V>();
                QuantizeRow(row, GlobalView<int8_t>(quantized), GlobalView<float>(scales), first + i, width);
                WaitPipe<HardEvent::V_MTE2>();
            }
            continue;
        }
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t bits = encoded[i], shift = ((bits >> 23) - 127U) << 23;
            auto pair = QuantBits((bits >> 16) & 127);
            union {
                uint32_t bits;
                float f;
            } reciprocal{pair.reciprocal - shift};
            scale.ReinterpretCast<uint32_t>().SetValue(i, pair.scale + shift);
            Muls(work[i * width], values[i * width], reciprocal.f, width);
        }
        PipeBarrier<PIPE_V>();
        auto fp16 = values.ReinterpretCast<half>();
        auto packed = raw.ReinterpretCast<int8_t>();
        Cast(fp16, work, RoundMode::CAST_ODD, length);
        PipeBarrier<PIPE_V>();
        Cast(packed, fp16, RoundMode::CAST_RINT, length);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<int8_t>(quantized)[first * width], packed, length);
        WaitPipe<HardEvent::S_MTE3>();
        DataCopyPad(GlobalView<float>(scales)[first], scale, DataCopyExtParams{1, n * 4, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
}

} // namespace mega_gdn
