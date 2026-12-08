// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include "chunk_matrices.h"
#include "prepare_activations.h"

namespace mega_gdn {
namespace paired {
using Row = Catlass::layout::RowMajor;
using Column = Catlass::layout::ColumnMajor;
constexpr uint32_t b = kChunkRows, d = kHeadDim, e = b * d, kb = 1024;

// Each AIC has two AIV peers and can pipeline two independent head slices.
// One set of four mode-2 flags belongs to each in-flight slice.
struct Slice {
    uint32_t head, start, width, lane;
    uint32_t memoryHead = 0xffffffffU;
    __aicore__ inline uint32_t StateHead() const
    {
        return memoryHead == 0xffffffffU ? head : memoryHead;
    }
    __aicore__ inline uint32_t Flag(uint32_t phase) const
    {
        return lane * 4 + phase;
    }
};

__aicore__ inline Slice GetSlice(uint32_t task, uint32_t wholeHeads, uint32_t groups, uint32_t lane, uint32_t sub,
                                 bool vector)
{
    // Leading heads have one owner. Each subsequent head is split into equal Dv stripes.
    const bool whole = task < wholeHeads;
    const uint32_t stripe = whole ? 0 : task - wholeHeads;
    const uint32_t head = whole ? task : wholeHeads + stripe / groups;
    const uint32_t full = whole ? d : d / groups;
    const uint32_t width = vector ? full / 2 : full;
    return {head, (stripe % groups) * full + sub * width, width, lane};
}

__aicore__ inline void Predict(GM_ADDR qkv, GM_ADDR cubeState, GM_ADDR pred, uint32_t j, uint32_t n, uint32_t k,
                               uint32_t v, Slice slice, uint32_t seedSlot = 0xffffffffU)
{
    const auto head = slice.head, start = slice.start, width = slice.width, channels = (2 * k + v) * d;
    CrossCoreWaitFlag(slice.Flag(3));

    auto key = qkv + 2 * (j * b * channels + 2 * (head / (v / k)) * e);
    auto state = cubeState + 2 * (slice.StateHead() * d + start) * d;
    if (seedSlot != 0xffffffffU) {
        ChunkProduct<Row, Column, b> product;
        product.Run(key, state, pred + 4 * (seedSlot * e + start), n, width, d, d, d, d);
        CrossCoreSetFlag<2, PIPE_FIX>(slice.Flag(0));
        return;
    }
    auto prediction = pred + 4 * ((j * v + head) * 2 * e + start);
    if (n == b) {
        ChunkProduct<Row, Column, 2 * b> product;
        product.Run(key, state, prediction, 2 * b, width, d, d, d, d);
    } else {
        // Each library product drains its local flags before the successor starts.
        for (uint32_t panel = 0; panel < 2; ++panel) {
            ChunkProduct<Row, Column, 2 * b> product;
            product.Run(key + panel * 2 * e, state, prediction + panel * 4 * e, n, width, d, d, d, d);
        }
    }
    CrossCoreSetFlag<2, PIPE_FIX>(slice.Flag(0));
}
template <class LA, class LB>
struct ResidentProduct {
    using B = typename ChunkProduct<LA, LB, 128>::Block;
    using A1 = typename B::LayoutAInL1;
    using B1 = typename B::LayoutBInL1;
    using A0 = typename B::LayoutAInL0;
    using B0 = typename B::LayoutBInL0;
    Catlass::Arch::Resource<Catlass::Arch::AtlasA2> res;
    __aicore__ inline void LoadA(uint32_t addr, GM_ADDR src, uint32_t m, uint32_t k, uint32_t lda)
    {
        auto a = res.l1Buf.template GetBufferByByte<bfloat16_t>(addr);
        typename B::CopyGmToL1A{}(a, GlobalView<bfloat16_t>(src), A1::template MakeLayout<bfloat16_t>(m, k),
                                  LA{m, k, lda});
    }
    __aicore__ inline void LoadB(uint32_t addr, GM_ADDR src, uint32_t k, uint32_t n, uint32_t ldb)
    {
        auto b = res.l1Buf.template GetBufferByByte<bfloat16_t>(addr);
        typename B::CopyGmToL1B{}(b, GlobalView<bfloat16_t>(src), B1::template MakeLayout<bfloat16_t>(k, n),
                                  LB{k, n, ldb});
    }
    __aicore__ inline void FetchA(uint32_t bank, uint32_t src, uint32_t m, uint32_t k)
    {
        auto dst = res.l0ABuf.template GetBufferByByte<bfloat16_t>(bank);
        auto l1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(src);
        typename B::CopyL1ToL0A{}(dst, l1, A0::template MakeLayout<bfloat16_t>((m + 15) / 16 * 16, k),
                                  A1::template MakeLayout<bfloat16_t>(m, k));
    }
    __aicore__ inline void FetchB(uint32_t bank, uint32_t src, uint32_t k, uint32_t n)
    {
        auto dst = res.l0BBuf.template GetBufferByByte<bfloat16_t>(bank);
        auto l1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(src);
        typename B::CopyL1ToL0B{}(dst, l1, B0::template MakeLayout<bfloat16_t>(k, (n + 15) / 16 * 16),
                                  B1::template MakeLayout<bfloat16_t>(k, n));
    }
    __aicore__ inline void Multiply(uint32_t ai, uint32_t bi, uint32_t acc, uint32_t m, uint32_t n, uint32_t k)
    {
        auto lhs = res.l0ABuf.template GetBufferByByte<bfloat16_t>(ai);
        auto rhs = res.l0BBuf.template GetBufferByByte<bfloat16_t>(bi);
        auto dst = res.l0CBuf.template GetBufferByByte<float>(acc);
        typename B::TileMmad{}(dst, lhs, rhs, (m + 15) / 16 * 16, (n + 15) / 16 * 16, k, true);
    }
    __aicore__ inline void Publish(uint32_t acc, GM_ADDR dest, uint32_t m, uint32_t n, uint32_t ldc)
    {
        auto dst = GlobalView<float>(dest);
        auto c0 = res.l0CBuf.template GetBufferByByte<float>(acc);
        auto layout = Catlass::layout::zN::MakeLayoutInL0C(Catlass::MakeCoord((m + 15) / 16 * 16, (n + 15) / 16 * 16));
        typename B::CopyL0CToGm{}(dst, c0, Row{m, n, ldc}, layout);
    }
    __aicore__ inline void Keep(uint32_t ai, uint32_t bi, uint32_t dest, uint32_t m, uint32_t n, uint32_t k,
                                uint32_t ldc)
    {
        auto a1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(ai),
             b1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(bi);
        auto a0 = res.l0ABuf.template GetBufferByByte<bfloat16_t>(0),
             b0 = res.l0BBuf.template GetBufferByByte<bfloat16_t>(0);
        auto c0 = res.l0CBuf.template GetBufferByByte<float>(0);
        uint32_t mr = (m + 15) / 16 * 16, nr = (n + 15) / 16 * 16;
        WaitPipe<HardEvent::MTE2_MTE1>();
        typename B::CopyL1ToL0A{}(a0, a1, A0::template MakeLayout<bfloat16_t>(mr, k),
                                  A1::template MakeLayout<bfloat16_t>(m, k));
        typename B::CopyL1ToL0B{}(b0, b1, B0::template MakeLayout<bfloat16_t>(k, nr),
                                  B1::template MakeLayout<bfloat16_t>(k, n));
        WaitPipe<HardEvent::MTE1_M>();
        typename B::TileMmad{}(c0, a0, b0, mr, nr, k, true);
        auto u = res.l1Buf.template GetBufferByByte<bfloat16_t>(dest);
        AscendC::FixpipeParamsV220 params(nr, mr, mr, mr, false);
        params.quantPre = QuantMode_t::F322BF16;
        WaitPipe<HardEvent::M_FIX>();
        AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(u, c0, params);
        WaitPipe<HardEvent::FIX_MTE1>();
        WaitPipe<HardEvent::M_MTE1>();
        WaitPipe<HardEvent::MTE1_MTE2>();
        WaitPipe<HardEvent::FIX_M>();
    }
    __aicore__ inline void Run(uint32_t ai, uint32_t bi, GM_ADDR out, uint32_t m, uint32_t n, uint32_t k, uint32_t ldc)
    {
        auto a1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(ai),
             b1 = res.l1Buf.template GetBufferByByte<bfloat16_t>(bi);
        auto a0 = res.l0ABuf.template GetBufferByByte<bfloat16_t>(0),
             b0 = res.l0BBuf.template GetBufferByByte<bfloat16_t>(0);
        auto c0 = res.l0CBuf.template GetBufferByByte<float>(0);
        uint32_t mr = (m + 15) / 16 * 16, nr = (n + 15) / 16 * 16;
        WaitPipe<HardEvent::MTE2_MTE1>();
        typename B::CopyL1ToL0A{}(a0, a1, A0::template MakeLayout<bfloat16_t>(mr, k),
                                  A1::template MakeLayout<bfloat16_t>(m, k));
        typename B::CopyL1ToL0B{}(b0, b1, B0::template MakeLayout<bfloat16_t>(k, nr),
                                  B1::template MakeLayout<bfloat16_t>(k, n));
        WaitPipe<HardEvent::MTE1_M>();
        typename B::TileMmad{}(c0, a0, b0, mr, nr, k, true);
        auto lc = Catlass::layout::zN::MakeLayoutInL0C(Catlass::MakeCoord(mr, nr));
        WaitPipe<HardEvent::M_FIX>();
        auto dest = GlobalView<float>(out);
        typename B::CopyL0CToGm{}(dest, c0, Row{m, n, ldc}, lc);
        WaitPipe<HardEvent::MTE1_MTE2>();
        WaitPipe<HardEvent::M_MTE1>();
        WaitPipe<HardEvent::FIX_M>();
    }
};
__aicore__ inline void UpdateProducts(GM_ADDR u, GM_ADDR coeff, GM_ADDR weighted, GM_ADDR local, GM_ADDR delta,
                                      uint32_t j, uint32_t n, uint32_t v, Slice slice, uint32_t seedSlot = 0xffffffffU)
{
    const auto head = slice.head, start = slice.start, width = slice.width;
    // The corrected innovation is consumed by two Cube products. Fixpipe writes
    // NZ once in L1. Its transpose is an nZ A operand for the state update.
    const uint32_t tile = j * v + head, srcTile = seedSlot == 0xffffffffU ? tile : seedSlot;
    constexpr uint32_t invBank = 0, rhsBank = 8192, uBank = 24576, wBank = 40960, aBank = 65536;
    auto wk = weighted + 2 * (j * v * b * (b + d) + v * b * b + head * e);
    ResidentProduct<Row, Row> solve;
    ResidentProduct<Column, Row> state;
    static_assert(std::is_same_v<typename decltype(state)::A1, Catlass::layout::nZ>, "state needs transposed NZ");
    static_assert(std::is_same_v<typename decltype(solve)::B1, Catlass::layout::zN>, "output needs NZ");
    solve.LoadA(invBank, coeff + 2 * tile * b * b, n, n, b);
    state.LoadB(wBank, wk, n, d, d);
    if (seedSlot == 0xffffffffU)
        solve.LoadA(aBank, weighted + 2 * (j * v * b * (b + d) + head * b * b), n, n, b);
    WaitPipe<HardEvent::MTE2_MTE1>();
    solve.FetchA(0, invBank, n, n);
    state.FetchB(16 * kb, wBank, n, d);
    if (seedSlot == 0xffffffffU)
        solve.FetchA(16 * kb, aBank, n, n);
    CrossCoreWaitFlag(slice.Flag(1));
    solve.LoadB(rhsBank, u + 2 * (srcTile * e + start), n, width, d);
    WaitPipe<HardEvent::MTE2_MTE1>();
    solve.FetchB(0, rhsBank, n, width);
    WaitPipe<HardEvent::MTE1_M>();
    solve.Multiply(0, 0, 0, n, width, n);
    uint32_t mr = (n + 15) / 16 * 16, nr = (width + 15) / 16 * 16;
    auto kept = solve.res.l1Buf.template GetBufferByByte<bfloat16_t>(uBank);
    auto c0 = solve.res.l0CBuf.template GetBufferByByte<float>(0);
    AscendC::FixpipeParamsV220 params(nr, mr, mr, mr, false);
    params.quantPre = QuantMode_t::F322BF16;
    WaitPipe<HardEvent::M_FIX>();
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_NZ>(kept, c0, params);
    WaitPipe<HardEvent::FIX_MTE1>();
    state.FetchA(32 * kb, uBank, width, n);
    WaitPipe<HardEvent::MTE1_M>();
    state.Multiply(32 * kb, 16 * kb, 32 * kb, width, d, n);
    if (seedSlot == 0xffffffffU)
        solve.FetchB(32 * kb, uBank, n, width);
    WaitPipe<HardEvent::M_FIX>();
    state.Publish(32 * kb, delta + 4 * (slice.StateHead() * d + start) * d, width, d, d);
    CrossCoreSetFlag<2, PIPE_FIX>(slice.Flag(2));
    if (seedSlot == 0xffffffffU) {
        WaitPipe<HardEvent::MTE1_M>();
        solve.Multiply(16 * kb, 32 * kb, 0, n, width, n);
        WaitPipe<HardEvent::M_FIX>();
        solve.Publish(0, local + 4 * (tile * e + start), n, width, d);
    }
    WaitPipe<HardEvent::MTE1_MTE2>();
    WaitPipe<HardEvent::M_MTE1>();
    WaitPipe<HardEvent::FIX_M>();
}
__aicore__ inline void Solve(GM_ADDR qkv, GM_ADDR coeff, GM_ADDR ep, GM_ADDR beta, GM_ADDR pred, GM_ADDR u, uint32_t j,
                             uint32_t n, uint32_t k, uint32_t v, Slice slice, LocalTensor<uint32_t> indices,
                             uint32_t seedSlot = 0xffffffffU)
{
    const auto head = slice.head, start = slice.start, width = slice.width, lane = slice.lane;
    auto decay = UbTensor<float>(4 * kb + lane * 128, b);
    auto scales = UbTensor<float>(10 * kb, b);
    auto broadcast = UbTensor<float>(12 * kb, b * 8);
    auto sol = UbTensor<float>(16 * kb, b * width), prior = UbTensor<float>(24 * kb, b * width);
    auto values = UbTensor<bfloat16_t>(116 * kb, b * width), packed = UbTensor<bfloat16_t>(120 * kb, b * width);
    uint32_t size = n * width, tile = j * v + head;
    const DataCopyParams load{static_cast<uint16_t>(n), static_cast<uint16_t>(width / 8),
                              static_cast<uint16_t>((d - width) / 8), 0};
    const DataCopyParams bfLoad{static_cast<uint16_t>(n), static_cast<uint16_t>(width / 16),
                                static_cast<uint16_t>((d - width) / 16), 0};
    const DataCopyParams bfStore{static_cast<uint16_t>(n), static_cast<uint16_t>(width / 16), 0,
                                 static_cast<uint16_t>((d - width) / 16)};

    WaitPipe<HardEvent::V_MTE2>();
    DataCopy(decay, GlobalView<float>(ep)[2 * tile * b], b);
    DataCopy(scales, GlobalView<float>(beta)[tile * b], b);
    DataCopy(values, GlobalView<bfloat16_t>(qkv)[j * b * (2 * k + v) * d + (2 * k + head) * e + start], bfLoad);
    WaitPipe<HardEvent::MTE2_V>();
    Cast(sol, values, RoundMode::CAST_NONE, size);

    Brcb(broadcast, decay, static_cast<uint8_t>((n + 7) / 8), {1, 8});
    CrossCoreWaitFlag(slice.Flag(0));
    DataCopy(prior, GlobalView<float>(pred)[(seedSlot == 0xffffffffU ? tile * 2 : seedSlot) * e + start], load);
    WaitPipe<HardEvent::MTE2_V>();
    const uint8_t stride = width / 8;
    Mul(prior, prior, broadcast, width, n, {1, 1, 0, stride, stride, 1});
    PipeBarrier<PIPE_V>();
    Sub(sol, sol, prior, size);
    Brcb(broadcast, scales, static_cast<uint8_t>((n + 7) / 8), {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(sol, sol, broadcast, width, n, {1, 1, 0, stride, stride, 1});
    PipeBarrier<PIPE_V>();
    WaitPipe<HardEvent::MTE3_V>();
    Cast(packed, sol, RoundMode::CAST_RINT, size);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopy(GlobalView<bfloat16_t>(u)[(seedSlot == 0xffffffffU ? tile : seedSlot) * e + start], packed, bfStore);
    CrossCoreSetFlag<2, PIPE_MTE3>(slice.Flag(1));
}
__aicore__ inline void OpenState(GM_ADDR saved, GM_ADDR cubeState, GM_ADDR cache, uint64_t slot, uint32_t v,
                                 bool firstWindow, bool warm, Slice slice)
{
    const uint32_t offset = (slice.head * d + slice.start) * d, count = slice.width * d;
    auto live = UbTensor<float>((128 + 32 * slice.lane) * kb, count);
    auto mirror = UbTensor<bfloat16_t>(64 * kb, count);
    WaitPipe<HardEvent::MTE3_V>();
    WaitPipe<HardEvent::MTE3_MTE2>();
    if (firstWindow && !warm) {
        Duplicate(live, 0.0f, count);
        PipeBarrier<PIPE_V>();
    } else {
        auto source = firstWindow ? cache + 4 * slot * v * d * d : saved;
        DataCopy(live, GlobalView<float>(source)[offset], count);
        WaitPipe<HardEvent::MTE2_V>();
    }
    Cast(mirror, live, RoundMode::CAST_RINT, count);
    WaitPipe<HardEvent::V_MTE3>();
    DataCopy(GlobalView<bfloat16_t>(cubeState)[offset], mirror, count);
    CrossCoreSetFlag<2, PIPE_MTE3>(slice.Flag(3));
}
__aicore__ inline void Commit(GM_ADDR states, GM_ADDR cubeState, GM_ADDR cache, GM_ADDR delta, uint32_t j, uint32_t n,
                              uint32_t rows, uint32_t v, uint64_t slot, bool endRequest, Slice slice)
{
    const auto head = slice.head, start = slice.start, width = slice.width, lane = slice.lane;
    const uint32_t count = width * d, stateOffset = (head * d + start) * d;
    auto live = UbTensor<float>((128 + 32 * lane) * kb, count), change = UbTensor<float>(32 * kb, count);
    auto mirror = UbTensor<bfloat16_t>(64 * kb, count);
    auto decay = UbTensor<float>(4 * kb + lane * 128, b);

    WaitPipe<HardEvent::V_MTE2>();
    WaitPipe<HardEvent::MTE2_S>();
    Muls(live, live, decay.GetValue(n - 1), count);
    PipeBarrier<PIPE_V>();
    CrossCoreWaitFlag(slice.Flag(2));
    DataCopy(change, GlobalView<float>(delta)[stateOffset], count);
    WaitPipe<HardEvent::MTE2_V>();


    Add(live, live, change, count);
    PipeBarrier<PIPE_V>();
    if ((j + 1) * b < rows) {
        WaitPipe<HardEvent::MTE3_V>();
        Cast(mirror, live, RoundMode::CAST_RINT, count);
        WaitPipe<HardEvent::V_MTE3>();
        DataCopy(GlobalView<bfloat16_t>(cubeState)[stateOffset], mirror, count);
    } else {
        WaitPipe<HardEvent::V_MTE3>();
        if (endRequest)
            DataCopy(GlobalView<float>(cache)[slot * v * d * d + stateOffset], live, count);
        else
            DataCopy(GlobalView<float>(states)[stateOffset], live, count);
    }
    CrossCoreSetFlag<2, PIPE_MTE3>(slice.Flag(3));
}
} // namespace paired

__aicore__ inline void PairRecurrence(GM_ADDR qkv, GM_ADDR ws, GM_ADDR cache, GM_ADDR beta, const BlockTiling &t,
                                      uint32_t rows, uint64_t slot, bool firstWindow, bool warm, bool endRequest,
                                      uint32_t active = 0)
{
    using namespace paired;
    uint32_t core = GetBlockIdx(), sub = 0;
    if ASCEND_IS_AIV {
        sub = GetSubBlockIdx();
        core /= GetSubBlockNum();
    }
    const uint32_t v = t.valueHeads, k = t.keyHeads, cores = active ? active : t.cubeCores;
    // On the 20-core A2, 27B has four more heads than AICs. Give each of
    // those four heads four column stripes so sixteen cores can share the tail.
    const uint32_t wholeHeads = (cores == 20 && v == 24) ? cores : 0;
    const uint32_t groups = wholeHeads ? 4 : ((2 * v <= cores) ? 2 : 1);
    const uint32_t tasks = wholeHeads + (v - wholeHeads) * groups;
    const auto &w = t.workspace;
    auto indices = UbTensor<uint32_t>(11 * kb, b);
    if ASCEND_IS_AIV {
        for (uint32_t r = 0; r < b; ++r)
            indices.SetValue(r, r * v * sizeof(float));
        WaitPipe<HardEvent::S_V>();
    }
    for (uint32_t first = core; first < tasks; first += 2 * cores) {
        const uint32_t lanes = (first + cores < tasks) ? 2 : 1;
        // With 16 owners, the two adjacent value heads use the same Q/K panel.
        const bool siblings = cores == 16 && v == 32 && k == 16;
        const uint32_t firstHead = siblings ? 2 * first : first;
        const uint32_t headStep = siblings ? 1 : cores;
        if ASCEND_IS_AIV {
            for (uint32_t lane = 0; lane < lanes; ++lane)
                OpenState(ws + w.state, ws + w.cubeState, cache, slot, v, firstWindow, warm,
                          GetSlice(firstHead + lane * headStep, wholeHeads, groups, lane, sub, true));
        }
        for (uint32_t j = 0; j * b < rows; ++j) {
            const uint32_t n = rows - j * b < b ? rows - j * b : b;
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                uint32_t task = firstHead + lane * headStep;
                if ASCEND_IS_AIC {
                    Predict(qkv, ws + w.cubeState, ws + w.predictions, j, n, k, v,
                            GetSlice(task, wholeHeads, groups, lane, 0, false));
                } else {
                    Solve(qkv, ws + w.coefficients, ws + w.decays, beta, ws + w.predictions, ws + w.innovations, j, n,
                          k, v, GetSlice(task, wholeHeads, groups, lane, sub, true), indices);
                }
            }
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                uint32_t task = firstHead + lane * headStep;
                if ASCEND_IS_AIC {
                    UpdateProducts(ws + w.innovations, ws + w.coefficients, ws + w.weighted, ws + w.localOutput,
                                   ws + w.deltaState, j, n, v, GetSlice(task, wholeHeads, groups, lane, 0, false));
                } else {
                    Commit(ws + w.state, ws + w.cubeState, cache, ws + w.deltaState, j, n, rows, v, slot, endRequest,
                           GetSlice(task, wholeHeads, groups, lane, sub, true));
                }
            }
        }
        if ASCEND_IS_AIC {
            for (uint32_t lane = 0; lane < lanes; ++lane)
                CrossCoreWaitFlag(4 * lane + 3);
        }
    }
}
} // namespace mega_gdn
