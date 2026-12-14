#ifndef SUPERALLOY_QUENCH_H
#define SUPERALLOY_QUENCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Status codes & thread-local diagnostics
// ============================================================================

typedef enum QuenchStatus {
    QUENCH_OK                     = 0,
    QUENCH_ERR_INVALID_ARG        = 1,
    QUENCH_ERR_UNSUPPORTED_DEVICE = 2,
    QUENCH_ERR_COMPILE            = 3,
    QUENCH_ERR_ARCHIVE            = 4,
    QUENCH_ERR_TIMEOUT            = 5,
    QUENCH_ERR_NOT_PERMITTED      = 6,
    QUENCH_ERR_OOM                = 7,
    QUENCH_ERR_ACCESS_REVOKED     = 8,
    QUENCH_ERR_INTERNAL           = 9,
} QuenchStatus;

/// Returns the thread-local error message recorded by the most recent failing
/// `quench_*` call (or "" if none). Pointer remains valid until the next
/// `quench_*` call on the same thread.
const char* quench_last_error(void);

// ============================================================================
// Opaque handles (ObjC++ Metal 4 objects held under ARC inside csrc/quench.mm)
// ============================================================================

typedef struct QuenchDevice                QuenchDevice;
typedef struct QuenchQueue                 QuenchQueue;
typedef struct QuenchAllocator             QuenchAllocator;
typedef struct QuenchCmdBuf                QuenchCmdBuf;
typedef struct QuenchResidencySet          QuenchResidencySet;
typedef struct QuenchBuffer                QuenchBuffer;
typedef struct QuenchHeap                  QuenchHeap;
typedef struct QuenchTensor                QuenchTensor;
typedef struct QuenchCompiler              QuenchCompiler;
typedef struct QuenchLibrary               QuenchLibrary;
typedef struct QuenchArchive               QuenchArchive;
typedef struct QuenchPipeline              QuenchPipeline;
typedef struct QuenchSharedEvent           QuenchSharedEvent;
typedef struct QuenchCounterHeap           QuenchCounterHeap;
typedef struct QuenchIndirectCommandBuffer QuenchIndirectCommandBuffer;

// ============================================================================
// Device discovery & capabilities
// ============================================================================

typedef struct QuenchDeviceInfo {
    char     name[128];
    bool     supports_metal4;
    bool     supports_apple10_nax;
    bool     supports_placement_sparse;
    uint8_t  _pad[5];
    uint64_t recommended_max_working_set_bytes;
    uint64_t current_allocated_bytes;
    uint64_t max_buffer_length;
    uint64_t timestamp_frequency_hz;
} QuenchDeviceInfo;

QuenchStatus quench_device_open(uint32_t ordinal, QuenchDevice** out);
QuenchStatus quench_device_info(const QuenchDevice* dev, QuenchDeviceInfo* out);
void         quench_device_destroy(QuenchDevice* dev);

// ============================================================================
// Queue, Command Allocator, and Command Buffer
// ============================================================================

QuenchStatus quench_queue_create(QuenchDevice* dev, const char* label, QuenchQueue** out);
QuenchStatus quench_queue_add_residency_set(QuenchQueue* q, QuenchResidencySet* set);
QuenchStatus quench_queue_remove_residency_set(QuenchQueue* q, QuenchResidencySet* set);
QuenchStatus quench_queue_signal_event(QuenchQueue* q, QuenchSharedEvent* ev, uint64_t value);
QuenchStatus quench_queue_wait_event(QuenchQueue* q, QuenchSharedEvent* ev, uint64_t value);
void         quench_queue_destroy(QuenchQueue* q);

QuenchStatus quench_allocator_create(QuenchDevice* dev, const char* label, QuenchAllocator** out);
QuenchStatus quench_allocator_reset(QuenchAllocator* alloc);
uint64_t     quench_allocator_allocated_bytes(const QuenchAllocator* alloc);
void         quench_allocator_destroy(QuenchAllocator* alloc);

QuenchStatus quench_cmdbuf_create(QuenchDevice* dev, const char* label, QuenchCmdBuf** out);
void         quench_cmdbuf_destroy(QuenchCmdBuf* cb);

// ============================================================================
// Buffers & Heaps
// ============================================================================

typedef void (*QuenchNoCopyDeallocFn)(void* ptr, size_t len, void* ctx);

QuenchStatus quench_buffer_alloc(QuenchDevice* dev, size_t len, uint32_t flags, QuenchBuffer** out);
QuenchStatus quench_buffer_wrap_nocopy(
    QuenchDevice* dev,
    void* page_aligned_ptr,
    size_t page_aligned_len,
    QuenchNoCopyDeallocFn dealloc,
    void* ctx,
    QuenchBuffer** out);
uint64_t     quench_buffer_gpu_address(const QuenchBuffer* buf);
void*        quench_buffer_contents(const QuenchBuffer* buf);
size_t       quench_buffer_length(const QuenchBuffer* buf);
uint64_t     quench_buffer_allocated_size(const QuenchBuffer* buf);
void         quench_buffer_destroy(QuenchBuffer* buf);

QuenchStatus quench_heap_create(QuenchDevice* dev, size_t size, QuenchHeap** out);
uint64_t     quench_heap_allocated_bytes(const QuenchHeap* heap);
void         quench_heap_destroy(QuenchHeap* heap);

// ============================================================================
// Single-Plane & Multi-Plane (UE8M0 block-32) MTLTensor
// ============================================================================

typedef enum QuenchTensorDataType {
    QUENCH_TENSOR_FLOAT32           = 0,
    QUENCH_TENSOR_FLOAT16           = 1,
    QUENCH_TENSOR_BFLOAT16          = 2,
    QUENCH_TENSOR_INT8              = 3,
    QUENCH_TENSOR_UINT8             = 4,
    QUENCH_TENSOR_INT16             = 5,
    QUENCH_TENSOR_UINT16            = 6,
    QUENCH_TENSOR_INT32             = 7,
    QUENCH_TENSOR_UINT32            = 8,
    QUENCH_TENSOR_INT4              = 9,
    QUENCH_TENSOR_UINT4             = 10,
    QUENCH_TENSOR_INT2              = 11,
    QUENCH_TENSOR_UINT2             = 12,
    QUENCH_TENSOR_METAL_FP4_E2M1    = 13,
    QUENCH_TENSOR_METAL_FP8_E4M3    = 14,
    QUENCH_TENSOR_METAL_FP8_E5M2    = 15,
    QUENCH_TENSOR_METAL_FP8_UE8M0   = 16,
} QuenchTensorDataType;

typedef struct QuenchTensorDesc {
    uint32_t            data_type;       // QuenchTensorDataType
    uint32_t            rank;            // 1..=16 (innermost dim first: dimensions[0] == K)
    int64_t             dimensions[16];
    int64_t             strides[16];     // In elements; strides[0] == 1
    const QuenchBuffer* data_buffer;
    uint64_t            data_offset;
    bool                has_scales_plane;
    uint8_t             _pad[7];
    const QuenchBuffer* scales_buffer;   // Required when has_scales_plane == true (UE8M0 block 32)
    uint64_t            scales_offset;
} QuenchTensorDesc;

QuenchStatus quench_tensor_create(
    QuenchDevice* dev,
    const QuenchTensorDesc* desc,
    QuenchTensor** out);
uint64_t     quench_tensor_resource_id(const QuenchTensor* tensor);
void         quench_tensor_destroy(QuenchTensor* tensor);

// ============================================================================
// Residency Sets
// ============================================================================

QuenchStatus quench_residency_set_create(
    QuenchDevice* dev,
    uint32_t initial_capacity,
    const char* label,
    QuenchResidencySet** out);
QuenchStatus quench_residency_add_buffers(
    QuenchResidencySet* set,
    QuenchBuffer* const* bufs,
    size_t count);
QuenchStatus quench_residency_add_tensors(
    QuenchResidencySet* set,
    QuenchTensor* const* tensors,
    size_t count);
QuenchStatus quench_residency_add_pipelines(
    QuenchResidencySet* set,
    QuenchPipeline* const* pipelines,
    size_t count);
QuenchStatus quench_residency_add_icbs(
    QuenchResidencySet* set,
    QuenchIndirectCommandBuffer* const* icbs,
    size_t count);
QuenchStatus quench_residency_commit(QuenchResidencySet* set);
QuenchStatus quench_residency_request(QuenchResidencySet* set);
QuenchStatus quench_residency_end(QuenchResidencySet* set);
uint64_t     quench_residency_allocated_bytes(const QuenchResidencySet* set);
void         quench_residency_destroy(QuenchResidencySet* set);

// ============================================================================
// Shared Events & Counter Heaps (GPU Timestamps)
// ============================================================================

QuenchStatus quench_shared_event_create(
    QuenchDevice* dev,
    uint64_t initial_value,
    QuenchSharedEvent** out);
uint64_t     quench_shared_event_signaled_value(const QuenchSharedEvent* ev);
QuenchStatus quench_shared_event_wait(
    const QuenchSharedEvent* ev,
    uint64_t value,
    uint64_t timeout_ms);
void         quench_shared_event_destroy(QuenchSharedEvent* ev);

QuenchStatus quench_counter_heap_create(
    QuenchDevice* dev,
    uint32_t count,
    const char* label,
    QuenchCounterHeap** out);
size_t       quench_counter_heap_entry_size(const QuenchDevice* dev);
QuenchStatus quench_counter_heap_resolve_cpu(
    const QuenchCounterHeap* heap,
    uint32_t start_idx,
    uint32_t count,
    uint64_t* out_timestamps);
void         quench_counter_heap_destroy(QuenchCounterHeap* heap);

// ============================================================================
// Preparation-Time Compiler & Zero-MSL / Zero-JIT Archive Loader
// ============================================================================

QuenchStatus quench_compiler_create(
    QuenchDevice* dev,
    bool capture_binaries,
    QuenchCompiler** out);
QuenchStatus quench_compiler_compile_library(
    QuenchCompiler* comp,
    const char* msl_utf8,
    size_t len,
    const char* include_dir,
    QuenchLibrary** out);
void         quench_library_destroy(QuenchLibrary* lib);
QuenchStatus quench_compiler_build_pipeline(
    QuenchCompiler* comp,
    QuenchLibrary* lib,
    const char* fn_name,
    const char* archive_label,
    uint32_t req_threads_x,
    bool support_icb,
    QuenchPipeline** out);
QuenchStatus quench_compiler_flush_archive(
    QuenchCompiler* comp,
    const char* file_path);
void         quench_compiler_destroy(QuenchCompiler* comp);

QuenchStatus quench_archive_open(
    QuenchDevice* dev,
    const char* verified_file_path,
    QuenchArchive** out);
QuenchStatus quench_archive_load_pipeline(
    QuenchArchive* arch,
    const char* fn_name,
    const char* archive_label,
    uint32_t req_threads_x,
    bool support_icb,
    QuenchPipeline** out);
void         quench_archive_destroy(QuenchArchive* arch);

uint32_t     quench_pipeline_max_total_threads(const QuenchPipeline* pso);
uint32_t     quench_pipeline_simd_width(const QuenchPipeline* pso);
void         quench_pipeline_destroy(QuenchPipeline* pso);

// ============================================================================
// Batched Zero-Overhead Step Encoding & Submission
// ============================================================================

typedef enum QuenchArgKind {
    QUENCH_ARG_GPU_ADDRESS   = 0, // MTLGPUAddress (buffer + offset)
    QUENCH_ARG_RESOURCE_ID   = 1, // MTLResourceID (MTLTensor)
    QUENCH_ARG_BUFFER_HANDLE = 2, // (uint64_t)(uintptr_t)(const QuenchBuffer*) for BufferCopy/Fill
} QuenchArgKind;

typedef enum QuenchOpType {
    QUENCH_OP_COMPUTE_DISPATCH = 0,
    QUENCH_OP_BUFFER_COPY      = 1,
    QUENCH_OP_BUFFER_FILL      = 2,
} QuenchOpType;

typedef enum QuenchBarrierMode {
    QUENCH_BARRIER_NONE         = 0,
    QUENCH_BARRIER_EXEC_ONLY    = 1, // MTL4VisibilityOptionNone
    QUENCH_BARRIER_DEVICE_FLUSH = 2, // MTL4VisibilityOptionDevice
} QuenchBarrierMode;

typedef struct QuenchArgBinding {
    uint8_t  slot;   // 0..30 (MTL4ArgumentTable maxBufferBindCount = 31)
    uint8_t  kind;   // QuenchArgKind
    uint16_t _pad;
    uint64_t value;  // Resolved 64-bit GPU address, MTLResourceID, or QuenchBuffer*
} QuenchArgBinding;

typedef struct QuenchOpDesc {
    uint32_t op_type;        // QuenchOpType: 0=ComputeDispatch, 1=BufferCopy, 2=BufferFill
    uint32_t pipeline_idx;   // Index into loaded QuenchPipeline table (for ComputeDispatch)
    uint32_t grid[3];        // threadgroupsPerGrid (or copy/fill [size, src/dst_off, dst_off/val])
    uint32_t tg[3];          // threadsPerThreadgroup
    uint32_t tg_mem_bytes;   // [[threadgroup(0)]] dynamic shared memory (multiple of 16, or 0)
    uint32_t arg_offset;     // Start index in flat QuenchArgBinding slice
    uint16_t arg_count;      // Number of bindings to update in MTL4ArgumentTable before dispatch
    uint16_t barrier_before; // QuenchBarrierMode
} QuenchOpDesc;

typedef void (*QuenchCommitCallback)(QuenchStatus status, const char* error_msg, void* ctx);

QuenchStatus quench_submit_program(
    QuenchQueue* q,
    QuenchAllocator* frame_alloc,
    QuenchCmdBuf* const* cbs,
    size_t n_cbs,
    uint32_t ops_per_cb_split,
    QuenchPipeline* const* pipelines,
    size_t n_pipelines,
    const QuenchOpDesc* ops,
    size_t n_ops,
    const QuenchArgBinding* bindings,
    size_t n_bindings,
    QuenchCounterHeap* timestamps,
    uint32_t ts_start_idx,
    uint64_t resolve_buf_gpu_addr,
    QuenchSharedEvent* fence_event,
    uint64_t signal_value,
    QuenchCommitCallback on_error_cb,
    void* cb_ctx);

// ============================================================================
// Indirect Command Buffer (ICB) Helpers (M0.4 Shootout)
// ============================================================================

typedef struct QuenchIcbBufferBinding {
    uint32_t            slot;
    uint32_t            _pad;
    const QuenchBuffer* buffer;
    uint64_t            offset;
} QuenchIcbBufferBinding;

typedef struct QuenchIcbOpDesc {
    uint32_t              cmd_index;
    uint32_t              tg_mem_bytes;
    const QuenchPipeline* pipeline;
    uint32_t              grid[3];
    uint32_t              tg[3];
    uint32_t              binding_offset;
    uint16_t              binding_count;
    uint16_t              barrier_before;
} QuenchIcbOpDesc;

QuenchStatus quench_icb_create(
    QuenchDevice* dev,
    uint32_t max_commands,
    uint32_t max_kernel_buffers,
    bool inherit_pipeline,
    bool inherit_buffers,
    QuenchIndirectCommandBuffer** out);

QuenchStatus quench_icb_encode(
    QuenchIndirectCommandBuffer* icb,
    const QuenchIcbOpDesc* ops,
    size_t n_ops,
    const QuenchIcbBufferBinding* bindings,
    size_t n_bindings);

QuenchStatus quench_icb_optimize(
    QuenchQueue* q,
    QuenchAllocator* alloc,
    QuenchCmdBuf* cb,
    QuenchIndirectCommandBuffer* icb,
    uint32_t start,
    uint32_t count,
    QuenchSharedEvent* fence_event,
    uint64_t signal_value);

QuenchStatus quench_icb_execute(
    QuenchQueue* q,
    QuenchAllocator* alloc,
    QuenchCmdBuf* cb,
    QuenchIndirectCommandBuffer* icb,
    uint32_t start,
    uint32_t count,
    QuenchCounterHeap* timestamps,
    uint32_t ts_start_idx,
    uint64_t resolve_buf_gpu_addr,
    QuenchSharedEvent* fence_event,
    uint64_t signal_value,
    QuenchCommitCallback on_error_cb,
    void* cb_ctx);

void quench_icb_destroy(QuenchIndirectCommandBuffer* icb);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // SUPERALLOY_QUENCH_H
