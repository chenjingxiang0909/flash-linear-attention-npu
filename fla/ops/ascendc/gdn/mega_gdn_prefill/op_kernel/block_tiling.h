// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include <cstdint>

namespace mega_gdn {
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kChunkRows = 32;
constexpr uint32_t kBatchWindowRows = 3072;
constexpr uint32_t kMaxBatchRequests = 16;
constexpr uint32_t kWindowRows = 4096;

struct Workspace {
    uint64_t sideConv, packQW, seedPrediction, seedInnovation, baPacked, linearFinal, linearRepair;
    uint64_t xq, xs, halo, state, cubeState;
    uint64_t projections, activations, gates, gram, coefficients, decays;
    uint64_t predictions, innovations, weighted, localOutput, deltaState;
    uint64_t splitSeed, splitRight, splitMirror, splitDelta, splitFlags;
    uint64_t gated, oq, os, outAccumulator, bytes, rows, chunkRows;
};

// The largest model dimensions fit in uint32_t. GM addressing and all byte
// products are 64-bit, including offsets into cache tensors with large slot IDs.
struct BlockTiling {
    Workspace workspace;
    uint64_t slots, convLength;
    uint32_t tokens, requests, hidden, keyHeads, valueHeads, cubeCores;
    uint32_t interleaved, quantMask;
    float eps;
};
} // namespace mega_gdn
