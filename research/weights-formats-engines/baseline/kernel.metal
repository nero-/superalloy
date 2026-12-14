//
// kernel.metal — 4-bit affine-quantized linear layer for Apple Silicon GPUs
//                y = W x        (W: [N, K] weight-major, x: [K] bf16)
//                Y = W X        (X: [M, K] row-major, M rows of bf16)
//
// Weight format (MLX "affine" quantization, group_size = 64, bits = 4):
//
//   packed : uint32_t[N][K/8]   row n holds K/8 words; the code for k in
//                               [8*w, 8*w+8) sits in word w, and code j of a
//                               word is (word >> (4*j)) & 0xF, i.e. element 0
//                               is in the least significant nibble.
//   scales : bf16[N][K/64]      one scale per group of 64 consecutive k
//   biases : bf16[N][K/64]      one bias  per group of 64 consecutive k
//   dequant: w[n][k] = scales[n][k/64] * q[n][k] + biases[n][k/64]
//
// PADDING CONTRACT (enforced by the host, lets every kernel run without
// guards in the k direction):
//   Kpad = roundUp(K, 1024)
//   packed rows  are Kpad/8 words   (words  past K/8  are zero)
//   scale / bias rows are Kpad/64   (entries past K/64 are zero)
//   Npad = roundUp(N, 128) packed/scale/bias rows exist (zero filled)
//   every x row is Kpad bf16 elements, elements >= K are zero
// Whatever the padding holds, its contribution to the dot product is +0.0f,
// so the accumulation is exact for the first K terms and adds nothing after.
//
// Kernels:
//   qmm_gemv_bf16        — M == 1, weight-streaming / activation-stationary.
//   qmm_tile_bf16        — M >= 2, BM = 32 x BN = 128 register-tiled GEMM.
//   qmm_tile_narrow_bf16 — 2 <= M <= 8, same GEMM with BM = 8.
//
// Compile: xcrun -sdk macosx metal -std=metal4.0 -c kernel.metal
//

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// bfloat16 <-> float.  Done by hand (no need for the bfloat16_t extension) so
// this compiles with any MSL 3.x/4.x toolchain: bf16 -> f32 is a 16-bit shift,
// f32 -> bf16 is round-to-nearest-even, matching CUDA/torch/MLX casts.
// ---------------------------------------------------------------------------

static inline float bf16_to_float(ushort h) {
    return as_type<float>((uint)h << 16);
}

static inline ushort float_to_bf16(float f) {
    uint u = as_type<uint>(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;              // RNE; mantissa overflow rounds to +/-inf
    return (ushort)(u >> 16);
}

// ---------------------------------------------------------------------------
// Problem shape, passed as one small constant buffer (index 5).
// ---------------------------------------------------------------------------

struct QmmDims {
    uint K;        // true input dimension
    uint N;        // true output dimension (number of weight rows)
    uint M;        // rows of X
    uint Kpad;     // roundUp(K, 1024) — row stride of packed / scales / X
    uint Npad;     // roundUp(N, 128)  — rows of packed / scales / biases
    uint groupM;   // GEMM grid swizzle: m-tiles per group (0 = no swizzle)
    uint pad0;
    uint pad1;
};

// ===========================================================================
//  Kernel 1 — GEMV (M == 1)
//
//  One threadgroup = 4 simdgroups x 8 output rows = 32 rows of W.  Inside a
//  simdgroup each lane owns 4 consecutive packed words = 32 codes, which lie
//  inside a single 64-element group, therefore:
//    * one uint4 (16 B) load per (row, lane); the 32 lanes of a warp cover
//      512 contiguous bytes of the row — fully coalesced,
//    * one scale + one bias per (row, lane, chunk); no cross-lane rescaling
//      is needed, so the reduction is a plain simd_sum,
//    * the 32 activations a lane needs are loaded once per chunk and reused
//      by all 8 rows it owns: x is read once per threadgroup.
// ===========================================================================

constant constexpr uint GEMV_SIMDGROUPS     = 4;
constant constexpr uint GEMV_ROWS_PER_SG    = 8;
constant constexpr uint GEMV_ROWS_PER_TG    = GEMV_SIMDGROUPS * GEMV_ROWS_PER_SG; // 32
constant constexpr uint GEMV_WORDS_PER_LANE = 4;                                  // 32 codes
constant constexpr uint GEMV_CHUNK_WORDS    = 32 * GEMV_WORDS_PER_LANE;           // 128

static inline void gemv_body(device const uint   *wq,
                             device const ushort *wsc,
                             device const ushort *wbi,
                             device const ushort *x,
                             device ushort       *y,
                             constant QmmDims    &d,
                             uint tgid,
                             uint tid)
{
    const uint N            = d.N;
    const uint Kpad         = d.Kpad;
    const uint wordsPerRow  = Kpad >> 3;
    const uint groupsPerRow = Kpad >> 6;

    const uint lane = tid & 31u;
    const uint sg   = tid >> 5u;
    const uint row0 = tgid * GEMV_ROWS_PER_TG + sg * GEMV_ROWS_PER_SG;

    if (row0 >= N) {                     // simdgroup-uniform: safe with simd_sum
        return;
    }

    float acc[GEMV_ROWS_PER_SG];
#pragma unroll
    for (uint r = 0; r < GEMV_ROWS_PER_SG; ++r) {
        acc[r] = 0.0f;
    }

    const uint nChunks = wordsPerRow / GEMV_CHUNK_WORDS;   // exact: Kpad % 1024 == 0

    for (uint c = 0; c < nChunks; ++c) {
        const uint wj = c * GEMV_CHUNK_WORDS + lane * GEMV_WORDS_PER_LANE;
        const uint g  = wj >> 3;         // 32 codes stay inside one 64-group
        const uint k0 = wj << 3;

        // ---- the 32 activations this lane needs, held in registers ---------
        float xv[32];
        device const ushort *xp = x + k0;
#pragma unroll
        for (uint t = 0; t < 8; ++t) {
            ushort4 h = *(device const ushort4 *)(xp + 4 * t);
            xv[4 * t + 0] = bf16_to_float(h.x);
            xv[4 * t + 1] = bf16_to_float(h.y);
            xv[4 * t + 2] = bf16_to_float(h.z);
            xv[4 * t + 3] = bf16_to_float(h.w);
        }

        // ---- stream 8 weight rows -----------------------------------------
#pragma unroll
        for (uint r = 0; r < GEMV_ROWS_PER_SG; ++r) {
            const uint row = row0 + r;
            if (row >= N) {              // uniform across the simdgroup
                break;
            }
            const float sc = bf16_to_float(wsc[row * groupsPerRow + g]);
            const float bi = bf16_to_float(wbi[row * groupsPerRow + g]);
            const uint4 w  = *(device const uint4 *)(wq + row * wordsPerRow + wj);

            float a = acc[r];
            const uint words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint word = words[j];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const float q = (float)((word >> (4 * t)) & 0xFu);
                    a = fma(fma(q, sc, bi), xv[8 * j + t], a);
                }
            }
            acc[r] = a;
        }
    }

    // ---- cross-lane reduction + epilogue ----------------------------------
#pragma unroll
    for (uint r = 0; r < GEMV_ROWS_PER_SG; ++r) {
        if (row0 + r >= N) {
            break;
        }
        const float total = simd_sum(acc[r]);
        if (lane == 0) {
            y[row0 + r] = float_to_bf16(total);
        }
    }
}

[[kernel]] void qmm_gemv_bf16(device const uint   *wq   [[buffer(0)]],
                              device const ushort *wsc  [[buffer(1)]],
                              device const ushort *wbi  [[buffer(2)]],
                              device const ushort *x    [[buffer(3)]],
                              device ushort       *y    [[buffer(4)]],
                              constant QmmDims    &dims [[buffer(5)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint tid  [[thread_index_in_threadgroup]])
{
    gemv_body(wq, wsc, wbi, x, y, dims, tgid, tid);
}

// ===========================================================================
//  Kernel 2 — tiled GEMM (M >= 2)
//
//  Threadgroup tile BM x BN = BM x 128, k-step BK = 16, 128 threads laid out
//  16 across N x 8 across M; each thread owns 8 columns x RPT rows of fp32
//  accumulators, so BM = 8*RPT.
//
//  W is dequantized into threadgroup memory once per k-step — one packed word
//  (8 codes) per thread, which is 2048 values for 8 KB of tgmem, i.e. 1/128th
//  of the FMAs in the step — and the inner loop is then pure fp32 FMA over
//  float4 tgmem loads: 4 k at a time, 4 x loads + 8 w loads for 8*RPT FMAs.
//
//  tgmem, RPT=4 (BM=32): 32*20 + 16*128 floats = 10.75 KB -> 2-3 threadgroups
//  per core with 8 KB X tiles, so no double buffering; the two barriers per
//  k-step are hidden by having 2-3 threadgroups resident.
// ===========================================================================

constant constexpr uint GEMM_BN      = 128;  // output columns per threadgroup
constant constexpr uint GEMM_BK      = 16;    // k elements per stage
constant constexpr uint GEMM_TX      = 16;    // threads along N
constant constexpr uint GEMM_TY      = 8;     // threads along M
constant constexpr uint GEMM_THREADS = GEMM_TX * GEMM_TY;  // 128
constant constexpr uint GEMM_NPT     = 8;     // accumulator columns per thread
constant constexpr uint GEMM_XPAD    = GEMM_BK + 4;        // Xs row stride (float4 aligned)

static_assert(GEMM_THREADS == GEMM_BN, "GEMV/GEMM W staging assumes one thread per column");

template <uint RPT>
static inline void gemm_body(device const uint   *wq,
                             device const ushort *wsc,
                             device const ushort *wbi,
                             device const ushort *x,
                             device ushort       *y,
                             constant QmmDims    &d,
                             threadgroup float   *Xs,   // [BM][GEMM_XPAD]
                             threadgroup float   *Ws,   // [GEMM_BK][GEMM_BN]
                             uint linearTg,
                             uint tid)
{
    constexpr uint BM = GEMM_TY * RPT;

    const uint K            = d.K;
    const uint N            = d.N;
    const uint M            = d.M;
    const uint Kpad         = d.Kpad;
    const uint Npad         = d.Npad;
    const uint wordsPerRow  = Kpad >> 3;
    const uint groupsPerRow = Kpad >> 6;

    // ---- tile coordinates; grouped (CUTLASS-style) swizzle so that the
    //      threadgroups resident at the same time share both X tiles and W
    //      tiles instead of each re-streaming one of the two operands.
    const uint tilesM = (M + BM - 1) / BM;
    const uint tilesN = Npad / GEMM_BN;
    uint mTile, nTile;
    const uint groupsM = (d.groupM > 0) ? (tilesM / d.groupM) : 0;
    if (groupsM > 0) {
        const uint perGroup = d.groupM * tilesN;
        const uint grp      = linearTg / perGroup;
        const uint idx      = linearTg - grp * perGroup;
        if (grp < groupsM) {
            mTile = grp * d.groupM + (idx % d.groupM);
            nTile = idx / d.groupM;
        } else {                                     // ragged tail
            const uint rest = linearTg - groupsM * perGroup;
            nTile = rest % tilesN;
            mTile = groupsM * d.groupM + rest / tilesN;
        }
    } else {
        nTile = linearTg % tilesN;
        mTile = linearTg / tilesN;
    }
    const uint m0 = mTile * BM;
    const uint n0 = nTile * GEMM_BN;

    const uint tx = tid % GEMM_TX;          // 0..15 -> 8 columns each
    const uint ty = tid / GEMM_TX;          // 0..7  -> RPT rows each
    const uint nBase = tx * GEMM_NPT;
    const uint mBase = ty * RPT;

    float acc[RPT][GEMM_NPT];
#pragma unroll
    for (uint r = 0; r < RPT; ++r) {
#pragma unroll
        for (uint c = 0; c < GEMM_NPT; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    constexpr uint X_CHUNKS_PER_ROW = GEMM_BK / 4;      // 4 (4 k values per chunk)
    constexpr uint X_CHUNKS         = BM * X_CHUNKS_PER_ROW;

    for (uint k0 = 0; k0 < Kpad; k0 += GEMM_BK) {

        // ---- stage X.  Rows past M are clamped; the epilogue drops them.
        for (uint chunk = tid; chunk < X_CHUNKS; chunk += GEMM_THREADS) {
            const uint m   = chunk / X_CHUNKS_PER_ROW;
            const uint k4  = (chunk % X_CHUNKS_PER_ROW) * 4;
            const uint row = min(m0 + m, M - 1);
            const ushort4 h = *(device const ushort4 *)(x + row * Kpad + k0 + k4);
            threadgroup float *dst = &Xs[m * GEMM_XPAD + k4];
            dst[0] = bf16_to_float(h.x);
            dst[1] = bf16_to_float(h.y);
            dst[2] = bf16_to_float(h.z);
            dst[3] = bf16_to_float(h.w);
        }

        // ---- stage W: dequantize BK x BN, one packed word per thread -------
        {
            const uint  g   = k0 >> 6;            // the whole BK block is in one group
            const uint  nid = n0 + tid;           // tid < GEMM_THREADS == GEMM_BN
            const float sc  = bf16_to_float(wsc[nid * groupsPerRow + g]);
            const float bi  = bf16_to_float(wbi[nid * groupsPerRow + g]);
            const uint2 w   = *(device const uint2 *)(wq + nid * wordsPerRow + (k0 >> 3));
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                Ws[t * GEMM_BN + tid] = fma((float)((w.x >> (4 * t)) & 0xFu), sc, bi);
            }
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                Ws[(8 + t) * GEMM_BN + tid] = fma((float)((w.y >> (4 * t)) & 0xFu), sc, bi);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- 4 k at a time: 4 x float4 + 8 w float4 -> 32*RPT FMAs ---------
#pragma unroll
        for (uint kk = 0; kk < GEMM_BK; kk += 4) {
            float4 xa[RPT];
#pragma unroll
            for (uint r = 0; r < RPT; ++r) {
                xa[r] = *(threadgroup const float4 *)(&Xs[(mBase + r) * GEMM_XPAD + kk]);
            }
#pragma unroll
            for (uint u = 0; u < 4; ++u) {
                const float4 w0 = *(threadgroup const float4 *)(&Ws[(kk + u) * GEMM_BN + nBase]);
                const float4 w1 = *(threadgroup const float4 *)(&Ws[(kk + u) * GEMM_BN + nBase + 4]);
                const float wv[GEMM_NPT] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (uint r = 0; r < RPT; ++r) {
                    const float xr = xa[r][u];
#pragma unroll
                    for (uint c = 0; c < GEMM_NPT; ++c) {
                        acc[r][c] = fma(xr, wv[c], acc[r][c]);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- epilogue ---------------------------------------------------------
    const uint nOut  = n0 + nBase;
    const bool fullN = (nOut + GEMM_NPT <= N);
#pragma unroll
    for (uint r = 0; r < RPT; ++r) {
        const uint row = m0 + mBase + r;
        if (row >= M) {
            continue;
        }
        device ushort *dst = y + row * N + nOut;
        if (fullN) {
            const ushort4 lo = {float_to_bf16(acc[r][0]), float_to_bf16(acc[r][1]),
                                float_to_bf16(acc[r][2]), float_to_bf16(acc[r][3])};
            const ushort4 hi = {float_to_bf16(acc[r][4]), float_to_bf16(acc[r][5]),
                                float_to_bf16(acc[r][6]), float_to_bf16(acc[r][7])};
            *(device ushort4 *)(dst)     = lo;
            *(device ushort4 *)(dst + 4) = hi;
        } else {
#pragma unroll
            for (uint c = 0; c < GEMM_NPT; ++c) {
                if (nOut + c < N) {
                    dst[c] = float_to_bf16(acc[r][c]);
                }
            }
        }
    }
}

// BM = 32 x BN = 128, used for M >= 9
[[kernel]] void qmm_tile_bf16(device const uint   *wq   [[buffer(0)]],
                              device const ushort *wsc  [[buffer(1)]],
                              device const ushort *wbi  [[buffer(2)]],
                              device const ushort *x    [[buffer(3)]],
                              device ushort       *y    [[buffer(4)]],
                              constant QmmDims    &dims [[buffer(5)]],
                              uint linearTg [[threadgroup_position_in_grid]],
                              uint tid      [[thread_index_in_threadgroup]])
{
    threadgroup float Xs[4 * GEMM_TY][GEMM_XPAD];   // BM = 32
    threadgroup float Ws[GEMM_BK][GEMM_BN];
    gemm_body<4>(wq, wsc, wbi, x, y, dims, &Xs[0][0], &Ws[0][0], linearTg, tid);
}

// BM = 8 x BN = 128, used for 2 <= M <= 8
[[kernel]] void qmm_tile_narrow_bf16(device const uint   *wq   [[buffer(0)]],
                                     device const ushort *wsc  [[buffer(1)]],
                                     device const ushort *wbi  [[buffer(2)]],
                                     device const ushort *x    [[buffer(3)]],
                                     device ushort       *y    [[buffer(4)]],
                                     constant QmmDims    &dims [[buffer(5)]],
                                     uint linearTg [[threadgroup_position_in_grid]],
                                     uint tid      [[thread_index_in_threadgroup]])
{
    threadgroup float Xs[1 * GEMM_TY][GEMM_XPAD];   // BM = 8
    threadgroup float Ws[GEMM_BK][GEMM_BN];
    gemm_body<1>(wq, wsc, wbi, x, y, dims, &Xs[0][0], &Ws[0][0], linearTg, tid);
}
