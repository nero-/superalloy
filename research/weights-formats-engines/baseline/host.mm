//
// host.mm — Objective-C++ host for the 4-bit affine-quantized linear layer.
//
// Metal 4 only: MTL4Compiler (in-process kernel compilation), MTL4CommandQueue /
// MTL4CommandAllocator / MTL4CommandBuffer / MTL4ComputeCommandEncoder,
// MTL4ArgumentTable for binding, MTLResidencySet for residency, MTLSharedEvent
// for CPU/GPU synchronisation.
//
// Build (macOS 26 SDK):
//   clang++ -std=c++17 -fobjc-arc -O2 -c host.mm -o host.o \
//       -framework Metal -framework Foundation
// Self-test (random layer, checks against an fp32 CPU reference):
//   clang++ -std=c++17 -fobjc-arc -O2 -DQMM_SELFTEST host.mm -o qmm_selftest \
//       -framework Metal -framework Foundation && ./qmm_selftest kernel.metal
//
// Layout contract with kernel.metal:
//   packed : uint32[N][K/8]   code j of word w = (word >> 4j) & 0xF, k = 8w + j
//   scales : bf16[N][K/64]
//   biases : bf16[N][K/64]
//   w[n][k] = scales[n][k/64] * q + biases[n][k/64]
//   x      : bf16[M][K]  row major, y : bf16[M][N] row major
//
// The host repacks the caller's MLX-layout arrays into padded Metal buffers
// (Kpad = roundUp(K,1024), Npad = roundUp(N,128), padding zeroed) so that the
// kernels need no k-direction bounds checks at all.  See kernel.metal.
//

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Mirrors struct QmmDims in kernel.metal.  8 x uint32 = 32 bytes.
// ---------------------------------------------------------------------------
struct QmmDims {
    uint32_t K;
    uint32_t N;
    uint32_t M;
    uint32_t Kpad;
    uint32_t Npad;
    uint32_t groupM;
    uint32_t pad0;
    uint32_t pad1;
};

namespace {

constexpr uint32_t kGroupsPerRowGroup = 64;   // quantization group size
constexpr uint32_t kGemmBN            = 128;  // must match GEMM_BN
constexpr uint32_t kGemmBK            = 16;   // must match GEMM_BK
constexpr uint32_t kGemmThreads       = 128;  // must match GEMM_THREADS
constexpr uint32_t kGemvThreads       = 128;  // 4 simdgroups
constexpr uint32_t kGemvRowsPerTg     = 32;   // must match GEMV_ROWS_PER_TG
constexpr uint32_t kGroupM            = 8;    // m-tiles per GEMM swizzle group

inline uint32_t roundUp(uint32_t v, uint32_t m) { return ((v + m - 1) / m) * m; }

inline float bf16ToFloat(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

inline uint16_t floatToBf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

}  // namespace

// ---------------------------------------------------------------------------
// QmmLayer: one quantized linear layer, ready to dispatch.
// ---------------------------------------------------------------------------
@interface QmmLayer : NSObject

// Compiles kernel.metal from source at init.  `queue` is shared by the caller.
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                 queue:(id<MTL4CommandQueue>)queue
                                source:(NSString *)metalSource
                                 error:(NSError **)error;

// Upload MLX-layout weights (cpu pointers, contiguous rows).  Repacks into the
// padded layout the kernels expect and commits residency.
- (BOOL)loadPackedWeights:(const void *)packed          // uint32[N][K/8]
                  weightsN:(uint32_t)N
                  weightsK:(uint32_t)K
                   scales:(const void *)scales          // bf16[N][K/64]
                    biases:(const void *)biases         // bf16[N][K/64]
                    error:(NSError **)error;

// Runs Y = W X.  x is bf16 [M][K] (CPU) or a GPU buffer; y is bf16 [M][N].
// Returns the output buffer and, for the synchronous variant, blocks the CPU.
- (nullable id<MTLBuffer>)encodeMatmulWithActivations:(const void *)xBF16
                                                 rows:(uint32_t)M
                                     commandAllocator:(id<MTL4CommandAllocator>)allocator
                                              waitFor:(BOOL)wait
                                                error:(NSError **)error;

@property (nonatomic, readonly) uint32_t N;
@property (nonatomic, readonly) uint32_t K;

// Tuning: M >= this uses the BM = 32 tile, below it the BM = 8 tile.
// Measured crossover on M5 Pro (K = N = 4096) is between M = 16 and M = 24.
@property (nonatomic) uint32_t wideTileMinRows;

@end

@implementation QmmLayer {
    id<MTLDevice>           _device;
    id<MTL4CommandQueue>    _queue;
    id<MTL4Compiler>        _compiler;
    id<MTLLibrary>          _library;

    id<MTLComputePipelineState> _gemvPSO;      // M == 1
    id<MTLComputePipelineState> _tileWidePSO;  // BM = 32
    id<MTLComputePipelineState> _tileNarrowPSO;// BM = 8

    id<MTL4ArgumentTable>   _argTable;
    id<MTLResidencySet>     _residency;
    id<MTLSharedEvent>      _event;
    uint64_t                _eventValue;

    id<MTLBuffer>           _wqBuf;    // Npad x Kpad/8 uint32
    id<MTLBuffer>           _wscBuf;   // Npad x Kpad/64 bf16
    id<MTLBuffer>           _wbiBuf;   // Npad x Kpad/64 bf16
    id<MTLBuffer>           _dimsBuf;
    id<MTLBuffer>           _xBuf;     // M x Kpad bf16
    id<MTLBuffer>           _yBuf;     // M x N  bf16

    uint32_t _N, _K, _Kpad, _Npad;
    uint32_t _xRows;
    uint32_t _wideTileMinRows;
    QmmDims  _dims;
}

@synthesize wideTileMinRows = _wideTileMinRows;

- (instancetype)initWithDevice:(id<MTLDevice>)device
                         queue:(id<MTL4CommandQueue>)queue
                        source:(NSString *)metalSource
                         error:(NSError **)error
{
    self = [super init];
    if (!self) return nil;

    _device = device;
    _queue  = queue;
    _wideTileMinRows = 20;

    // ---- Metal 4 compiler + runtime library compilation -------------------
    MTL4CompilerDescriptor *cDesc = [MTL4CompilerDescriptor new];
    _compiler = [device newCompilerWithDescriptor:cDesc error:error];
    if (!_compiler) return nil;

    MTL4LibraryDescriptor *lDesc = [MTL4LibraryDescriptor new];
    lDesc.name    = @"qmm_kernels";
    lDesc.source  = metalSource;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;        // bit-exact dequant, no reassociation
    lDesc.options = opts;
    _library = [_compiler newLibraryWithDescriptor:lDesc error:error];
    if (!_library) return nil;

    // ---- pipeline states -------------------------------------------------
    _gemvPSO       = [self newPipeline:@"qmm_gemv_bf16"        error:error];
    _tileWidePSO   = [self newPipeline:@"qmm_tile_bf16"        error:error];
    _tileNarrowPSO = [self newPipeline:@"qmm_tile_narrow_bf16" error:error];
    if (!_gemvPSO || !_tileWidePSO || !_tileNarrowPSO) return nil;

    // ---- argument table: 6 buffer bindings, contents set at load time -----
    MTL4ArgumentTableDescriptor *atDesc = [MTL4ArgumentTableDescriptor new];
    atDesc.maxBufferBindCount = 6;
    atDesc.initializeBindings = YES;
    _argTable = [device newArgumentTableWithDescriptor:atDesc error:error];
    if (!_argTable) return nil;

    // ---- residency set: Metal 4 requires explicit residency ---------------
    MTLResidencySetDescriptor *rsDesc = [MTLResidencySetDescriptor new];
    rsDesc.initialCapacity = 8;
    _residency = [device newResidencySetWithDescriptor:rsDesc error:error];
    if (!_residency) return nil;
    [_queue addResidencySet:_residency];

    // ---- completion signalling -------------------------------------------
    _event      = [device newSharedEvent];
    _eventValue = 0;

    _dimsBuf = [device newBufferWithLength:sizeof(QmmDims)
                                   options:MTLResourceStorageModeShared];
    [_residency addAllocation:_dimsBuf];
    [_residency commit];

    return self;
}

- (id<MTLComputePipelineState>)newPipeline:(NSString *)name error:(NSError **)error
{
    MTL4LibraryFunctionDescriptor *fDesc = [MTL4LibraryFunctionDescriptor new];
    fDesc.name    = name;
    fDesc.library = _library;

    MTL4ComputePipelineDescriptor *pDesc = [MTL4ComputePipelineDescriptor new];
    pDesc.computeFunctionDescriptor = fDesc;
    pDesc.label = name;
    pDesc.requiredThreadsPerThreadgroup = MTLSizeMake(kGemmThreads, 1, 1);
    pDesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    return [_compiler newComputePipelineStateWithDescriptor:pDesc
                                        compilerTaskOptions:nil
                                                      error:error];
}

- (BOOL)loadPackedWeights:(const void *)packed
                 weightsN:(uint32_t)N
                 weightsK:(uint32_t)K
                   scales:(const void *)scales
                   biases:(const void *)biases
                    error:(NSError **)error
{
    if (K % kGroupsPerRowGroup != 0) {
        if (error) *error = [NSError errorWithDomain:@"qmm" code:1 userInfo:@{
            NSLocalizedDescriptionKey : @"K must be a multiple of the 64-element group size" }];
        return NO;
    }

    _N    = N;
    _K    = K;
    _Kpad = roundUp(K, 1024);          // 1024 keeps the GEMV chunking exact
    _Npad = roundUp(N, kGemmBN);

    const size_t wordsPerRowIn  = K / 8;
    const size_t groupsPerRowIn = K / 64;
    const size_t wordsPerRowOut  = _Kpad / 8;
    const size_t groupsPerRowOut = _Kpad / 64;

    const size_t wqLen  = (size_t)_Npad * wordsPerRowOut * 4;
    const size_t wscLen = (size_t)_Npad * groupsPerRowOut * 2;

    // Zero-filled shared buffers: padding rows/entries are exactly 0, and the
    // padded x tail is 0, so padded lanes contribute +0.0f to every dot.
    _wqBuf  = [_device newBufferWithLength:wqLen  options:MTLResourceStorageModeShared];
    _wscBuf = [_device newBufferWithLength:wscLen options:MTLResourceStorageModeShared];
    _wbiBuf = [_device newBufferWithLength:wscLen options:MTLResourceStorageModeShared];
    if (!_wqBuf || !_wscBuf || !_wbiBuf) return NO;

    memset(_wqBuf.contents,  0, wqLen);
    memset(_wscBuf.contents, 0, wscLen);
    memset(_wbiBuf.contents, 0, wscLen);

    const uint8_t *pk = (const uint8_t *)packed;
    const uint8_t *sc = (const uint8_t *)scales;
    const uint8_t *bi = (const uint8_t *)biases;
    for (uint32_t n = 0; n < _N; ++n) {
        memcpy((uint8_t *)_wqBuf.contents  + (size_t)n * wordsPerRowOut * 4,
               pk + (size_t)n * wordsPerRowIn * 4, wordsPerRowIn * 4);
        memcpy((uint8_t *)_wscBuf.contents + (size_t)n * groupsPerRowOut * 2,
               sc + (size_t)n * groupsPerRowIn * 2, groupsPerRowIn * 2);
        memcpy((uint8_t *)_wbiBuf.contents + (size_t)n * groupsPerRowOut * 2,
               bi + (size_t)n * groupsPerRowIn * 2, groupsPerRowIn * 2);
    }

    // Bind weight buffers once; the addresses never change after this point.
    [_argTable setAddress:_wqBuf.gpuAddress  atIndex:0];
    [_argTable setAddress:_wscBuf.gpuAddress atIndex:1];
    [_argTable setAddress:_wbiBuf.gpuAddress atIndex:2];
    [_argTable setAddress:_dimsBuf.gpuAddress atIndex:5];

    [_residency addAllocation:_wqBuf];
    [_residency addAllocation:_wscBuf];
    [_residency addAllocation:_wbiBuf];
    [_residency commit];

    return YES;
}

- (BOOL)growActivationsTo:(uint32_t)M error:(NSError **)error
{
    if (_xBuf && _xRows >= M) return YES;

    const size_t xLen = (size_t)M * _Kpad * 2;
    const size_t yLen = (size_t)M * _N * 2;
    _xBuf = [_device newBufferWithLength:xLen options:MTLResourceStorageModeShared];
    _yBuf = [_device newBufferWithLength:yLen options:MTLResourceStorageModeShared];
    if (!_xBuf || !_yBuf) return NO;
    memset(_xBuf.contents, 0, xLen);        // keeps the padded tail zero forever
    _xRows = M;
    [_argTable setAddress:_yBuf.gpuAddress atIndex:4];
    [_residency addAllocation:_xBuf];
    [_residency addAllocation:_yBuf];
    [_residency commit];
    return YES;
}

- (id<MTLBuffer>)encodeMatmulWithActivations:(const void *)xBF16
                                        rows:(uint32_t)M
                            commandAllocator:(id<MTL4CommandAllocator>)allocator
                                     waitFor:(BOOL)wait
                                       error:(NSError **)error
{
    if (!_wqBuf) {
        if (error) *error = [NSError errorWithDomain:@"qmm" code:2 userInfo:@{
            NSLocalizedDescriptionKey : @"weights not loaded" }];
        return nil;
    }
    if (M == 0) return nil;
    if (![self growActivationsTo:M error:error]) return nil;

    // ---- stage activations: copy rows, padded tail stays zero --------------
    {
        const uint8_t *src = (const uint8_t *)xBF16;
        uint8_t *dst = (uint8_t *)_xBuf.contents;
        for (uint32_t m = 0; m < M; ++m) {
            memcpy(dst + (size_t)m * _Kpad * 2, src + (size_t)m * _K * 2, (size_t)_K * 2);
        }
        [_argTable setAddress:_xBuf.gpuAddress atIndex:3];
    }

    _dims.K      = _K;
    _dims.N      = _N;
    _dims.M      = M;
    _dims.Kpad   = _Kpad;
    _dims.Npad   = _Npad;
    _dims.groupM = kGroupM;
    _dims.pad0   = 0;
    _dims.pad1   = 0;
    memcpy(_dimsBuf.contents, &_dims, sizeof(QmmDims));

    // ---- pick a kernel and a grid ----------------------------------------
    id<MTLComputePipelineState> pso;
    MTLSize threadgroups;
    if (M == 1) {
        pso = _gemvPSO;
        const uint32_t nGroups = (_N + kGemvRowsPerTg - 1) / kGemvRowsPerTg;
        threadgroups = MTLSizeMake(nGroups, 1, 1);
    } else {
        const uint32_t rpt = (M >= _wideTileMinRows) ? 4u : 1u;   // BM = 32 or 8
        const uint32_t bm  = 8u * rpt;
        pso = (rpt == 1) ? _tileNarrowPSO : _tileWidePSO;
        const uint32_t tilesM = (M + bm - 1) / bm;
        const uint32_t tilesN = _Npad / kGemmBN;
        threadgroups = MTLSizeMake((NSUInteger)tilesM * tilesN, 1, 1);
    }

    // ---- encode ----------------------------------------------------------
    id<MTL4CommandBuffer> cb = [_device newCommandBuffer];
    [cb beginCommandBufferWithAllocator:allocator];

    id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setArgumentTable:_argTable];
    [enc dispatchThreadgroups:threadgroups
        threadsPerThreadgroup:MTLSizeMake(kGemmThreads, 1, 1)];
    [enc endEncoding];
    [cb endCommandBuffer];

    [_queue commit:&cb count:1];

    const uint64_t value = ++_eventValue;
    [_queue signalEvent:_event value:value];

    if (wait) {
        [_event waitUntilSignaledValue:value timeoutMS:10000];
    }
    return _yBuf;
}

@end

// ===========================================================================
//  Self-test: random layer, GPU vs fp32 CPU reference.
// ===========================================================================
#ifdef QMM_SELFTEST

#include <random>

static void referenceMatmul(const std::vector<uint32_t> &packed,
                            const std::vector<uint16_t> &scales,
                            const std::vector<uint16_t> &biases,
                            uint32_t N, uint32_t K,
                            const std::vector<uint16_t> &x, uint32_t M,
                            std::vector<uint16_t> &y)
{
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t word = packed[(size_t)n * (K / 8) + k / 8];
                float q = float((word >> (4 * (k % 8))) & 0xF);
                float w = bf16ToFloat(scales[(size_t)n * (K / 64) + k / 64]) * q
                        + bf16ToFloat(biases[(size_t)n * (K / 64) + k / 64]);
                acc = fmaf(w, bf16ToFloat(x[(size_t)m * K + k]), acc);
            }
            y[(size_t)m * N + n] = floatToBf16(acc);
        }
    }
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        NSString *path = (argc > 1) ? @(argv[1]) : @"kernel.metal";
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:path
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "cannot read %s\n", path.UTF8String);
            return 1;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "no Metal device\n"); return 1; }
        printf("device: %s\n", device.name.UTF8String);

        id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
        id<MTL4CommandAllocator> allocator = [device newCommandAllocator];

        QmmLayer *layer = [[QmmLayer alloc] initWithDevice:device
                                                    queue:queue
                                                   source:src
                                                    error:&err];
        if (!layer) { fprintf(stderr, "init: %s\n", err.description.UTF8String); return 1; }

        // A fairly adversarial shape: K not a multiple of 1024, N not a
        // multiple of 128, so all padding paths run.
        const uint32_t K = 4096 + 64, N = 1536 + 64;
        const uint32_t Ms[] = {1, 2, 5, 8, 9, 32, 33, 64, 257};

        std::mt19937 rng(1234);
        std::uniform_int_distribution<uint32_t> code(0, 15);
        std::vector<uint32_t> packed((size_t)N * (K / 8));
        std::vector<uint16_t> scales((size_t)N * (K / 64));
        std::vector<uint16_t> biases((size_t)N * (K / 64));
        for (auto &w : packed) { uint32_t v = 0; for (int j = 0; j < 8; ++j) v |= code(rng) << (4 * j); w = v; }
        for (auto &s : scales) s = floatToBf16(0.01f + 0.001f * float(rng() % 20));
        for (auto &b : biases) b = floatToBf16(-0.05f + 0.001f * float(rng() % 20));

        if (![layer loadPackedWeights:packed.data() weightsN:N weightsK:K
                               scales:scales.data() biases:biases.data() error:&err]) {
            fprintf(stderr, "load: %s\n", err.description.UTF8String);
            return 1;
        }

        std::normal_distribution<float> nrm(0.0f, 1.0f);
        int failures = 0;
        for (uint32_t M : Ms) {
            std::vector<uint16_t> x((size_t)M * K), ref((size_t)M * N);
            for (auto &v : x) v = floatToBf16(nrm(rng));
            referenceMatmul(packed, scales, biases, N, K, x, M, ref);

            id<MTLBuffer> yb = [layer encodeMatmulWithActivations:x.data()
                                                            rows:M
                                                commandAllocator:allocator
                                                         waitFor:YES
                                                           error:&err];
            if (!yb) { fprintf(stderr, "encode M=%u: %s\n", M, err.description.UTF8String); return 1; }

            const uint16_t *y = (const uint16_t *)yb.contents;
            double maxAbs = 0.0, maxRel = 0.0;
            for (size_t i = 0; i < (size_t)M * N; ++i) {
                double a = bf16ToFloat(y[i]), b = bf16ToFloat(ref[i]);
                double d = fabs(a - b);
                maxAbs = std::max(maxAbs, d);
                if (fabs(b) > 1e-3) maxRel = std::max(maxRel, d / fabs(b));
            }
            printf("M=%-4u  max|abs|=%.4g  max rel=%.3g  %s\n",
                   M, maxAbs, maxRel, (maxRel < 2e-2 ? "ok" : "MISMATCH"));
            if (maxRel >= 2e-2) ++failures;
        }
        printf("%s\n", failures ? "FAILED" : "all shapes ok");
        return failures ? 1 : 0;
    }
}

#endif  // QMM_SELFTEST
