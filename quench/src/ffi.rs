#![allow(dead_code)]

use std::ffi::{c_char, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuenchStatus {
    Ok = 0,
    InvalidArg = 1,
    UnsupportedDevice = 2,
    Compile = 3,
    Archive = 4,
    Timeout = 5,
    NotPermitted = 6,
    Oom = 7,
    AccessRevoked = 8,
    Internal = 9,
}

#[repr(C)]
pub struct QuenchDevice {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchQueue {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchAllocator {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchCmdBuf {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchResidencySet {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchBuffer {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchHeap {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchTensor {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchCompiler {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchLibrary {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchArchive {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchPipeline {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchSharedEvent {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchCounterHeap {
    _private: [u8; 0],
}
#[repr(C)]
pub struct QuenchIndirectCommandBuffer {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QuenchDeviceInfoRaw {
    pub name: [c_char; 128],
    pub supports_metal4: bool,
    pub supports_apple10_nax: bool,
    pub supports_placement_sparse: bool,
    pub _pad: [u8; 5],
    pub recommended_max_working_set_bytes: u64,
    pub current_allocated_bytes: u64,
    pub max_buffer_length: u64,
    pub timestamp_frequency_hz: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuenchTensorDescRaw {
    pub data_type: u32,
    pub rank: u32,
    pub dimensions: [i64; 16],
    pub strides: [i64; 16],
    pub data_buffer: *const QuenchBuffer,
    pub data_offset: u64,
    pub has_scales_plane: bool,
    pub _pad: [u8; 7],
    pub scales_buffer: *const QuenchBuffer,
    pub scales_offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuenchArgBinding {
    pub slot: u8,
    pub kind: u8,
    pub _pad: u16,
    pub value: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuenchOpDesc {
    pub op_type: u32,
    pub pipeline_idx: u32,
    pub grid: [u32; 3],
    pub tg: [u32; 3],
    pub tg_mem_bytes: u32,
    pub arg_offset: u32,
    pub arg_count: u16,
    pub barrier_before: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuenchIcbBufferBinding {
    pub slot: u32,
    pub _pad: u32,
    pub buffer: *const QuenchBuffer,
    pub offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuenchIcbOpDesc {
    pub cmd_index: u32,
    pub tg_mem_bytes: u32,
    pub pipeline: *const QuenchPipeline,
    pub grid: [u32; 3],
    pub tg: [u32; 3],
    pub binding_offset: u32,
    pub binding_count: u16,
    pub barrier_before: u16,
}

pub type QuenchNoCopyDeallocFn = extern "C" fn(*mut c_void, usize, *mut c_void);
pub type QuenchCommitCallback = extern "C" fn(QuenchStatus, *const c_char, *mut c_void);

unsafe extern "C" {
    pub fn quench_last_error() -> *const c_char;

    pub fn quench_device_open(ordinal: u32, out: *mut *mut QuenchDevice) -> QuenchStatus;
    pub fn quench_device_info(
        dev: *const QuenchDevice,
        out: *mut QuenchDeviceInfoRaw,
    ) -> QuenchStatus;
    pub fn quench_device_destroy(dev: *mut QuenchDevice);

    pub fn quench_queue_create(
        dev: *mut QuenchDevice,
        label: *const c_char,
        out: *mut *mut QuenchQueue,
    ) -> QuenchStatus;
    pub fn quench_queue_add_residency_set(
        q: *mut QuenchQueue,
        set: *mut QuenchResidencySet,
    ) -> QuenchStatus;
    pub fn quench_queue_remove_residency_set(
        q: *mut QuenchQueue,
        set: *mut QuenchResidencySet,
    ) -> QuenchStatus;
    pub fn quench_queue_signal_event(
        q: *mut QuenchQueue,
        ev: *mut QuenchSharedEvent,
        value: u64,
    ) -> QuenchStatus;
    pub fn quench_queue_wait_event(
        q: *mut QuenchQueue,
        ev: *mut QuenchSharedEvent,
        value: u64,
    ) -> QuenchStatus;
    pub fn quench_queue_destroy(q: *mut QuenchQueue);

    pub fn quench_allocator_create(
        dev: *mut QuenchDevice,
        label: *const c_char,
        out: *mut *mut QuenchAllocator,
    ) -> QuenchStatus;
    pub fn quench_allocator_reset(alloc: *mut QuenchAllocator) -> QuenchStatus;
    pub fn quench_allocator_allocated_bytes(alloc: *const QuenchAllocator) -> u64;
    pub fn quench_allocator_destroy(alloc: *mut QuenchAllocator);

    pub fn quench_cmdbuf_create(
        dev: *mut QuenchDevice,
        label: *const c_char,
        out: *mut *mut QuenchCmdBuf,
    ) -> QuenchStatus;
    pub fn quench_cmdbuf_destroy(cb: *mut QuenchCmdBuf);

    pub fn quench_buffer_alloc(
        dev: *mut QuenchDevice,
        len: usize,
        flags: u32,
        out: *mut *mut QuenchBuffer,
    ) -> QuenchStatus;
    pub fn quench_buffer_wrap_nocopy(
        dev: *mut QuenchDevice,
        page_aligned_ptr: *mut c_void,
        page_aligned_len: usize,
        dealloc: Option<QuenchNoCopyDeallocFn>,
        ctx: *mut c_void,
        out: *mut *mut QuenchBuffer,
    ) -> QuenchStatus;
    pub fn quench_buffer_gpu_address(buf: *const QuenchBuffer) -> u64;
    pub fn quench_buffer_contents(buf: *const QuenchBuffer) -> *mut c_void;
    pub fn quench_buffer_length(buf: *const QuenchBuffer) -> usize;
    pub fn quench_buffer_allocated_size(buf: *const QuenchBuffer) -> u64;
    pub fn quench_buffer_destroy(buf: *mut QuenchBuffer);

    pub fn quench_heap_create(
        dev: *mut QuenchDevice,
        size: usize,
        out: *mut *mut QuenchHeap,
    ) -> QuenchStatus;
    pub fn quench_heap_allocated_bytes(heap: *const QuenchHeap) -> u64;
    pub fn quench_heap_destroy(heap: *mut QuenchHeap);

    pub fn quench_tensor_create(
        dev: *mut QuenchDevice,
        desc: *const QuenchTensorDescRaw,
        out: *mut *mut QuenchTensor,
    ) -> QuenchStatus;
    pub fn quench_tensor_resource_id(tensor: *const QuenchTensor) -> u64;
    pub fn quench_tensor_destroy(tensor: *mut QuenchTensor);

    pub fn quench_residency_set_create(
        dev: *mut QuenchDevice,
        initial_capacity: u32,
        label: *const c_char,
        out: *mut *mut QuenchResidencySet,
    ) -> QuenchStatus;
    pub fn quench_residency_add_buffers(
        set: *mut QuenchResidencySet,
        bufs: *const *mut QuenchBuffer,
        count: usize,
    ) -> QuenchStatus;
    pub fn quench_residency_add_tensors(
        set: *mut QuenchResidencySet,
        tensors: *const *mut QuenchTensor,
        count: usize,
    ) -> QuenchStatus;
    pub fn quench_residency_add_pipelines(
        set: *mut QuenchResidencySet,
        pipelines: *const *mut QuenchPipeline,
        count: usize,
    ) -> QuenchStatus;
    pub fn quench_residency_add_icbs(
        set: *mut QuenchResidencySet,
        icbs: *const *mut QuenchIndirectCommandBuffer,
        count: usize,
    ) -> QuenchStatus;
    pub fn quench_residency_commit(set: *mut QuenchResidencySet) -> QuenchStatus;
    pub fn quench_residency_request(set: *mut QuenchResidencySet) -> QuenchStatus;
    pub fn quench_residency_end(set: *mut QuenchResidencySet) -> QuenchStatus;
    pub fn quench_residency_allocated_bytes(set: *const QuenchResidencySet) -> u64;
    pub fn quench_residency_destroy(set: *mut QuenchResidencySet);

    pub fn quench_shared_event_create(
        dev: *mut QuenchDevice,
        initial_value: u64,
        out: *mut *mut QuenchSharedEvent,
    ) -> QuenchStatus;
    pub fn quench_shared_event_signaled_value(ev: *const QuenchSharedEvent) -> u64;
    pub fn quench_shared_event_wait(
        ev: *const QuenchSharedEvent,
        value: u64,
        timeout_ms: u64,
    ) -> QuenchStatus;
    pub fn quench_shared_event_destroy(ev: *mut QuenchSharedEvent);

    pub fn quench_counter_heap_create(
        dev: *mut QuenchDevice,
        count: u32,
        label: *const c_char,
        out: *mut *mut QuenchCounterHeap,
    ) -> QuenchStatus;
    pub fn quench_counter_heap_entry_size(dev: *const QuenchDevice) -> usize;
    pub fn quench_counter_heap_resolve_cpu(
        heap: *const QuenchCounterHeap,
        start_idx: u32,
        count: u32,
        out_timestamps: *mut u64,
    ) -> QuenchStatus;
    pub fn quench_counter_heap_destroy(heap: *mut QuenchCounterHeap);

    pub fn quench_compiler_create(
        dev: *mut QuenchDevice,
        capture_binaries: bool,
        out: *mut *mut QuenchCompiler,
    ) -> QuenchStatus;
    pub fn quench_compiler_compile_library(
        comp: *mut QuenchCompiler,
        msl_utf8: *const c_char,
        len: usize,
        include_dir: *const c_char,
        out: *mut *mut QuenchLibrary,
    ) -> QuenchStatus;
    pub fn quench_library_destroy(lib: *mut QuenchLibrary);
    pub fn quench_compiler_build_pipeline(
        comp: *mut QuenchCompiler,
        lib: *mut QuenchLibrary,
        fn_name: *const c_char,
        archive_label: *const c_char,
        req_threads_x: u32,
        support_icb: bool,
        out: *mut *mut QuenchPipeline,
    ) -> QuenchStatus;
    pub fn quench_compiler_flush_archive(
        comp: *mut QuenchCompiler,
        file_path: *const c_char,
    ) -> QuenchStatus;
    pub fn quench_compiler_destroy(comp: *mut QuenchCompiler);

    pub fn quench_archive_open(
        dev: *mut QuenchDevice,
        verified_file_path: *const c_char,
        out: *mut *mut QuenchArchive,
    ) -> QuenchStatus;
    pub fn quench_archive_load_pipeline(
        arch: *mut QuenchArchive,
        fn_name: *const c_char,
        archive_label: *const c_char,
        req_threads_x: u32,
        support_icb: bool,
        out: *mut *mut QuenchPipeline,
    ) -> QuenchStatus;
    pub fn quench_archive_destroy(arch: *mut QuenchArchive);

    pub fn quench_pipeline_max_total_threads(pso: *const QuenchPipeline) -> u32;
    pub fn quench_pipeline_simd_width(pso: *const QuenchPipeline) -> u32;
    pub fn quench_pipeline_destroy(pso: *mut QuenchPipeline);

    #[allow(clippy::too_many_arguments)]
    pub fn quench_submit_program(
        q: *mut QuenchQueue,
        frame_alloc: *mut QuenchAllocator,
        cbs: *const *mut QuenchCmdBuf,
        n_cbs: usize,
        ops_per_cb_split: u32,
        pipelines: *const *mut QuenchPipeline,
        n_pipelines: usize,
        ops: *const QuenchOpDesc,
        n_ops: usize,
        bindings: *const QuenchArgBinding,
        n_bindings: usize,
        timestamps: *mut QuenchCounterHeap,
        ts_start_idx: u32,
        resolve_buf_gpu_addr: u64,
        fence_event: *mut QuenchSharedEvent,
        signal_value: u64,
        on_error_cb: Option<QuenchCommitCallback>,
        cb_ctx: *mut c_void,
    ) -> QuenchStatus;

    pub fn quench_icb_create(
        dev: *mut QuenchDevice,
        max_commands: u32,
        max_kernel_buffers: u32,
        inherit_pipeline: bool,
        inherit_buffers: bool,
        out: *mut *mut QuenchIndirectCommandBuffer,
    ) -> QuenchStatus;
    pub fn quench_icb_encode(
        icb: *mut QuenchIndirectCommandBuffer,
        ops: *const QuenchIcbOpDesc,
        n_ops: usize,
        bindings: *const QuenchIcbBufferBinding,
        n_bindings: usize,
    ) -> QuenchStatus;
    #[allow(clippy::too_many_arguments)]
    pub fn quench_icb_optimize(
        q: *mut QuenchQueue,
        alloc: *mut QuenchAllocator,
        cb: *mut QuenchCmdBuf,
        icb: *mut QuenchIndirectCommandBuffer,
        start: u32,
        count: u32,
        fence_event: *mut QuenchSharedEvent,
        signal_value: u64,
    ) -> QuenchStatus;
    #[allow(clippy::too_many_arguments)]
    pub fn quench_icb_execute(
        q: *mut QuenchQueue,
        alloc: *mut QuenchAllocator,
        cb: *mut QuenchCmdBuf,
        icb: *mut QuenchIndirectCommandBuffer,
        start: u32,
        count: u32,
        timestamps: *mut QuenchCounterHeap,
        ts_start_idx: u32,
        resolve_buf_gpu_addr: u64,
        fence_event: *mut QuenchSharedEvent,
        signal_value: u64,
        on_error_cb: Option<QuenchCommitCallback>,
        cb_ctx: *mut c_void,
    ) -> QuenchStatus;
    pub fn quench_icb_destroy(icb: *mut QuenchIndirectCommandBuffer);
}
