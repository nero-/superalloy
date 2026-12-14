//! `superalloy-quench`: Narrow Metal 4 HAL (ObjC++20 / C-ABI + safe Rust wrappers).
//!
//! Enforces the macOS 27.2.1 Metal 4 SDK contracts:
//! - `id<MTLDevice>` gated on `MTLGPUFamilyMetal4`
//! - `MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked` buffers + 16 KiB `newBufferWithBytesNoCopy:`
//! - Single-plane & `UE8M0` block-32 multi-plane `MTLTensor` with strict stride/offset validation
//! - Queue-attached `MTLResidencySet`, `MTLSharedEvent` fencing, `MTL4CounterHeap` GPU timestamps
//! - `MTLLanguageVersion4_1` compilation + `CaptureBinaries`-only `MTL4Archive` flush
//! - Zero-MSL / zero-JIT archive loading via `newLibraryWithURL:` + `newArchiveWithURL:`
//! - Single-FFI-call batched `quench_submit_program` & `MTLIndirectCommandBuffer` replay

pub mod error;
pub mod ffi;
pub mod program;

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::slice;

use serde::Serialize;

pub use error::QuenchError;
pub use program::{ArgBinding, ArgKind, BarrierMode, IcbBatch, OpType, Program};

use crate::ffi::{
    QuenchAllocator, QuenchArchive, QuenchBuffer, QuenchCmdBuf, QuenchCompiler, QuenchCounterHeap,
    QuenchDevice, QuenchDeviceInfoRaw, QuenchHeap, QuenchIndirectCommandBuffer, QuenchLibrary,
    QuenchPipeline, QuenchQueue, QuenchResidencySet, QuenchSharedEvent, QuenchTensor,
    QuenchTensorDescRaw,
};

fn c_string(s: &str, field: &str) -> Result<CString, QuenchError> {
    CString::new(s)
        .map_err(|_| QuenchError::InvalidArg(format!("{field} contains interior NUL byte")))
}

// ============================================================================
// Device & DeviceInfo
// ============================================================================

#[derive(Debug, Clone, Serialize)]
pub struct DeviceInfo {
    pub name: String,
    pub supports_metal4: bool,
    pub supports_apple10_nax: bool,
    pub supports_placement_sparse: bool,
    pub recommended_max_working_set_bytes: u64,
    pub current_allocated_bytes: u64,
    pub max_buffer_length: u64,
    pub timestamp_frequency_hz: u64,
}

pub struct Device {
    raw: NonNull<QuenchDevice>,
}

// SAFETY: Metal devices are thread-safe ObjC handles.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Device {
    /// Open Metal device at `ordinal` (0 = default GPU), requiring `MTLGPUFamilyMetal4`.
    pub fn open(ordinal: u32) -> Result<Self, QuenchError> {
        let mut ptr: *mut QuenchDevice = ptr::null_mut();
        // SAFETY: out pointer is valid stack memory.
        let st = unsafe { ffi::quench_device_open(ordinal, &mut ptr) };
        QuenchError::from_status(st)?;
        let raw = NonNull::new(ptr).ok_or_else(|| {
            QuenchError::Internal("quench_device_open returned null handle".to_string())
        })?;
        Ok(Self { raw })
    }

    pub fn info(&self) -> Result<DeviceInfo, QuenchError> {
        let mut raw_info = QuenchDeviceInfoRaw {
            name: [0; 128],
            supports_metal4: false,
            supports_apple10_nax: false,
            supports_placement_sparse: false,
            _pad: [0; 5],
            recommended_max_working_set_bytes: 0,
            current_allocated_bytes: 0,
            max_buffer_length: 0,
            timestamp_frequency_hz: 0,
        };
        // SAFETY: self.raw is valid; raw_info is valid stack memory.
        let st = unsafe { ffi::quench_device_info(self.raw.as_ptr(), &mut raw_info) };
        QuenchError::from_status(st)?;
        // SAFETY: quench_device_info zero-initializes and NUL-terminates `name`.
        let name = unsafe { CStr::from_ptr(raw_info.name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(DeviceInfo {
            name,
            supports_metal4: raw_info.supports_metal4,
            supports_apple10_nax: raw_info.supports_apple10_nax,
            supports_placement_sparse: raw_info.supports_placement_sparse,
            recommended_max_working_set_bytes: raw_info.recommended_max_working_set_bytes,
            current_allocated_bytes: raw_info.current_allocated_bytes,
            max_buffer_length: raw_info.max_buffer_length,
            timestamp_frequency_hz: raw_info.timestamp_frequency_hz,
        })
    }

    pub fn create_queue(&self, label: &str) -> Result<Queue, QuenchError> {
        let c_lbl = c_string(label, "label")?;
        let mut ptr: *mut QuenchQueue = ptr::null_mut();
        let st = unsafe { ffi::quench_queue_create(self.raw.as_ptr(), c_lbl.as_ptr(), &mut ptr) };
        QuenchError::from_status(st)?;
        Ok(Queue {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn create_allocator(&self, label: &str) -> Result<CommandAllocator, QuenchError> {
        let c_lbl = c_string(label, "label")?;
        let mut ptr: *mut QuenchAllocator = ptr::null_mut();
        let st =
            unsafe { ffi::quench_allocator_create(self.raw.as_ptr(), c_lbl.as_ptr(), &mut ptr) };
        QuenchError::from_status(st)?;
        Ok(CommandAllocator {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn create_command_buffer(&self, label: &str) -> Result<CommandBuffer, QuenchError> {
        let c_lbl = c_string(label, "label")?;
        let mut ptr: *mut QuenchCmdBuf = ptr::null_mut();
        let st = unsafe { ffi::quench_cmdbuf_create(self.raw.as_ptr(), c_lbl.as_ptr(), &mut ptr) };
        QuenchError::from_status(st)?;
        Ok(CommandBuffer {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn alloc_buffer(&self, len: usize) -> Result<Buffer, QuenchError> {
        let mut ptr: *mut QuenchBuffer = ptr::null_mut();
        let st = unsafe { ffi::quench_buffer_alloc(self.raw.as_ptr(), len, 0, &mut ptr) };
        QuenchError::from_status(st)?;
        Ok(Buffer {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    /// Wrap an existing 16 KiB-aligned memory region (e.g., `flux::MappedRegion`) without copy.
    ///
    /// # Safety
    /// The caller must guarantee `page_aligned_ptr..page_aligned_ptr + page_aligned_len` stays
    /// valid until the returned `Buffer` is dropped (or until `dealloc` runs).
    pub unsafe fn wrap_buffer_nocopy(
        &self,
        page_aligned_ptr: *mut c_void,
        page_aligned_len: usize,
        dealloc: Option<ffi::QuenchNoCopyDeallocFn>,
        ctx: *mut c_void,
    ) -> Result<Buffer, QuenchError> {
        let mut ptr: *mut QuenchBuffer = ptr::null_mut();
        let st = unsafe {
            ffi::quench_buffer_wrap_nocopy(
                self.raw.as_ptr(),
                page_aligned_ptr,
                page_aligned_len,
                dealloc,
                ctx,
                &mut ptr,
            )
        };
        QuenchError::from_status(st)?;
        Ok(Buffer {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    /// Zero-copy wrap a `superalloy_flux::MappedRegion`, transferring `munmap` ownership into
    /// Metal's deallocator block so the mapping outlives all GPU references cleanly.
    pub fn wrap_mapped_region(
        &self,
        region: superalloy_flux::MappedRegion,
    ) -> Result<Buffer, QuenchError> {
        extern "C" fn munmap_dealloc(ptr: *mut c_void, len: usize, _ctx: *mut c_void) {
            // SAFETY: ptr & len originated from MappedRegion::into_raw_parts.
            unsafe {
                let _ = superalloy_flux::munmap_raw(ptr.cast::<u8>(), len);
            }
        }
        let (ptr, len) = region.into_raw_parts();
        // SAFETY: Metal owns the mapping via munmap_dealloc; if wrap fails, we unmap below.
        match unsafe { self.wrap_buffer_nocopy(ptr.cast(), len, Some(munmap_dealloc), ptr::null_mut()) }
        {
            Ok(buf) => Ok(buf),
            Err(e) => {
                unsafe {
                    let _ = superalloy_flux::munmap_raw(ptr, len);
                }
                Err(e)
            }
        }
    }

    pub fn create_heap(&self, size: usize) -> Result<Heap, QuenchError> {
        let mut ptr: *mut QuenchHeap = ptr::null_mut();
        let st = unsafe { ffi::quench_heap_create(self.raw.as_ptr(), size, &mut ptr) };
        QuenchError::from_status(st)?;
        Ok(Heap {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn create_tensor(&self, desc: &TensorDesc<'_>) -> Result<Tensor, QuenchError> {
        if desc.dimensions.is_empty() || desc.dimensions.len() > 16 {
            return Err(QuenchError::InvalidArg(
                "tensor rank must be in 1..=16".to_string(),
            ));
        }
        if desc.dimensions.len() != desc.strides.len() {
            return Err(QuenchError::InvalidArg(
                "dimensions.len() must equal strides.len()".to_string(),
            ));
        }
        let mut dims = [0i64; 16];
        let mut strides = [0i64; 16];
        for (i, (&d, &s)) in desc.dimensions.iter().zip(desc.strides.iter()).enumerate() {
            dims[i] = d;
            strides[i] = s;
        }
        let raw_desc = QuenchTensorDescRaw {
            data_type: desc.data_type as u32,
            rank: desc.dimensions.len() as u32,
            dimensions: dims,
            strides,
            data_buffer: desc.data_buffer.raw_ptr(),
            data_offset: desc.data_offset,
            has_scales_plane: desc.scales_plane.is_some(),
            _pad: [0; 7],
            scales_buffer: desc
                .scales_plane
                .map(|(b, _)| b.raw_ptr().cast_const())
                .unwrap_or(ptr::null()),
            scales_offset: desc.scales_plane.map(|(_, off)| off).unwrap_or(0),
        };
        let mut ptr: *mut QuenchTensor = ptr::null_mut();
        let st = unsafe { ffi::quench_tensor_create(self.raw.as_ptr(), &raw_desc, &mut ptr) };
        QuenchError::from_status(st)?;
        Ok(Tensor {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn create_residency_set(
        &self,
        initial_capacity: u32,
        label: &str,
    ) -> Result<ResidencySet, QuenchError> {
        let c_lbl = c_string(label, "label")?;
        let mut ptr: *mut QuenchResidencySet = ptr::null_mut();
        let st = unsafe {
            ffi::quench_residency_set_create(
                self.raw.as_ptr(),
                initial_capacity,
                c_lbl.as_ptr(),
                &mut ptr,
            )
        };
        QuenchError::from_status(st)?;
        Ok(ResidencySet {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn create_shared_event(&self, initial_value: u64) -> Result<SharedEvent, QuenchError> {
        let mut ptr: *mut QuenchSharedEvent = ptr::null_mut();
        let st = unsafe {
            ffi::quench_shared_event_create(self.raw.as_ptr(), initial_value, &mut ptr)
        };
        QuenchError::from_status(st)?;
        Ok(SharedEvent {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn create_counter_heap(&self, count: u32, label: &str) -> Result<CounterHeap, QuenchError> {
        let c_lbl = c_string(label, "label")?;
        let mut ptr: *mut QuenchCounterHeap = ptr::null_mut();
        let st = unsafe {
            ffi::quench_counter_heap_create(self.raw.as_ptr(), count, c_lbl.as_ptr(), &mut ptr)
        };
        QuenchError::from_status(st)?;
        Ok(CounterHeap {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn counter_heap_entry_size(&self) -> usize {
        unsafe { ffi::quench_counter_heap_entry_size(self.raw.as_ptr()) }
    }

    pub fn create_compiler(&self, capture_binaries: bool) -> Result<Compiler, QuenchError> {
        let mut ptr: *mut QuenchCompiler = ptr::null_mut();
        let st = unsafe {
            ffi::quench_compiler_create(self.raw.as_ptr(), capture_binaries, &mut ptr)
        };
        QuenchError::from_status(st)?;
        Ok(Compiler {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn open_archive(&self, path: impl AsRef<Path>) -> Result<Archive, QuenchError> {
        let s = path.as_ref().to_str().ok_or_else(|| {
            QuenchError::InvalidArg("archive path is not valid UTF-8".to_string())
        })?;
        let c_path = c_string(s, "archive_path")?;
        let mut ptr: *mut QuenchArchive = ptr::null_mut();
        let st = unsafe { ffi::quench_archive_open(self.raw.as_ptr(), c_path.as_ptr(), &mut ptr) };
        QuenchError::from_status(st)?;
        Ok(Archive {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn create_icb(
        &self,
        max_commands: u32,
        max_kernel_buffers: u32,
        inherit_pipeline: bool,
        inherit_buffers: bool,
    ) -> Result<IndirectCommandBuffer, QuenchError> {
        let mut ptr: *mut QuenchIndirectCommandBuffer = ptr::null_mut();
        let st = unsafe {
            ffi::quench_icb_create(
                self.raw.as_ptr(),
                max_commands,
                max_kernel_buffers,
                inherit_pipeline,
                inherit_buffers,
                &mut ptr,
            )
        };
        QuenchError::from_status(st)?;
        Ok(IndirectCommandBuffer {
            raw: NonNull::new(ptr).unwrap(),
        })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe { ffi::quench_device_destroy(self.raw.as_ptr()) };
    }
}

// ============================================================================
// Queue, Allocator, CommandBuffer
// ============================================================================

pub struct Queue {
    raw: NonNull<QuenchQueue>,
}

unsafe impl Send for Queue {}

impl Queue {
    pub fn add_residency_set(&self, set: &ResidencySet) -> Result<(), QuenchError> {
        let st = unsafe { ffi::quench_queue_add_residency_set(self.raw.as_ptr(), set.raw.as_ptr()) };
        QuenchError::from_status(st)
    }

    pub fn remove_residency_set(&self, set: &ResidencySet) -> Result<(), QuenchError> {
        let st =
            unsafe { ffi::quench_queue_remove_residency_set(self.raw.as_ptr(), set.raw.as_ptr()) };
        QuenchError::from_status(st)
    }

    pub fn signal_event(&self, ev: &SharedEvent, value: u64) -> Result<(), QuenchError> {
        let st = unsafe { ffi::quench_queue_signal_event(self.raw.as_ptr(), ev.raw.as_ptr(), value) };
        QuenchError::from_status(st)
    }

    pub fn wait_event(&self, ev: &SharedEvent, value: u64) -> Result<(), QuenchError> {
        let st = unsafe { ffi::quench_queue_wait_event(self.raw.as_ptr(), ev.raw.as_ptr(), value) };
        QuenchError::from_status(st)
    }

    /// Encode and commit an entire `Program` in one C-ABI call.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_program(
        &self,
        frame_alloc: &CommandAllocator,
        cbs: &[&CommandBuffer],
        ops_per_cb_split: u32,
        pipelines: &[&Pipeline],
        program: &Program,
        timestamps: Option<(&CounterHeap, u32, u64)>,
        fence_event: Option<(&SharedEvent, u64)>,
        on_error: Option<(ffi::QuenchCommitCallback, *mut c_void)>,
    ) -> Result<(), QuenchError> {
        let cb_ptrs: Vec<*mut QuenchCmdBuf> = cbs.iter().map(|c| c.raw.as_ptr()).collect();
        let pso_ptrs: Vec<*mut QuenchPipeline> = pipelines.iter().map(|p| p.raw.as_ptr()).collect();
        let (ts_ptr, ts_idx, resolve_addr) = match timestamps {
            Some((h, idx, addr)) => (h.raw.as_ptr(), idx, addr),
            None => (ptr::null_mut(), 0, 0),
        };
        let (ev_ptr, sig_val) = match fence_event {
            Some((ev, v)) => (ev.raw.as_ptr(), v),
            None => (ptr::null_mut(), 0),
        };
        let (err_cb, err_ctx) = match on_error {
            Some((cb, ctx)) => (Some(cb), ctx),
            None => (None, ptr::null_mut()),
        };

        let st = unsafe {
            ffi::quench_submit_program(
                self.raw.as_ptr(),
                frame_alloc.raw.as_ptr(),
                cb_ptrs.as_ptr(),
                cb_ptrs.len(),
                ops_per_cb_split,
                pso_ptrs.as_ptr(),
                pso_ptrs.len(),
                program.ops().as_ptr(),
                program.ops().len(),
                program.bindings().as_ptr(),
                program.bindings().len(),
                ts_ptr,
                ts_idx,
                resolve_addr,
                ev_ptr,
                sig_val,
                err_cb,
                err_ctx,
            )
        };
        QuenchError::from_status(st)
    }

    /// Zero-allocation hot-path submission taking pre-collected raw handle slices.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_program_raw(
        &self,
        frame_alloc: &CommandAllocator,
        cb_ptrs: &[*mut QuenchCmdBuf],
        ops_per_cb_split: u32,
        pipeline_ptrs: &[*mut QuenchPipeline],
        program: &Program,
        timestamps: Option<(&CounterHeap, u32, u64)>,
        fence_event: Option<(&SharedEvent, u64)>,
        on_error: Option<(ffi::QuenchCommitCallback, *mut c_void)>,
    ) -> Result<(), QuenchError> {
        let (ts_ptr, ts_idx, resolve_addr) = match timestamps {
            Some((h, idx, addr)) => (h.raw.as_ptr(), idx, addr),
            None => (ptr::null_mut(), 0, 0),
        };
        let (ev_ptr, sig_val) = match fence_event {
            Some((ev, v)) => (ev.raw.as_ptr(), v),
            None => (ptr::null_mut(), 0),
        };
        let (err_cb, err_ctx) = match on_error {
            Some((cb, ctx)) => (Some(cb), ctx),
            None => (None, ptr::null_mut()),
        };

        let st = unsafe {
            ffi::quench_submit_program(
                self.raw.as_ptr(),
                frame_alloc.raw.as_ptr(),
                cb_ptrs.as_ptr(),
                cb_ptrs.len(),
                ops_per_cb_split,
                pipeline_ptrs.as_ptr(),
                pipeline_ptrs.len(),
                program.ops().as_ptr(),
                program.ops().len(),
                program.bindings().as_ptr(),
                program.bindings().len(),
                ts_ptr,
                ts_idx,
                resolve_addr,
                ev_ptr,
                sig_val,
                err_cb,
                err_ctx,
            )
        };
        QuenchError::from_status(st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn optimize_icb(
        &self,
        alloc: &CommandAllocator,
        cb: &CommandBuffer,
        icb: &IndirectCommandBuffer,
        start: u32,
        count: u32,
        fence_event: Option<(&SharedEvent, u64)>,
    ) -> Result<(), QuenchError> {
        let (ev_ptr, sig_val) = match fence_event {
            Some((ev, v)) => (ev.raw.as_ptr(), v),
            None => (ptr::null_mut(), 0),
        };
        let st = unsafe {
            ffi::quench_icb_optimize(
                self.raw.as_ptr(),
                alloc.raw.as_ptr(),
                cb.raw.as_ptr(),
                icb.raw.as_ptr(),
                start,
                count,
                ev_ptr,
                sig_val,
            )
        };
        QuenchError::from_status(st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_icb(
        &self,
        alloc: &CommandAllocator,
        cb: &CommandBuffer,
        icb: &IndirectCommandBuffer,
        start: u32,
        count: u32,
        timestamps: Option<(&CounterHeap, u32, u64)>,
        fence_event: Option<(&SharedEvent, u64)>,
        on_error: Option<(ffi::QuenchCommitCallback, *mut c_void)>,
    ) -> Result<(), QuenchError> {
        let (ts_ptr, ts_idx, resolve_addr) = match timestamps {
            Some((h, idx, addr)) => (h.raw.as_ptr(), idx, addr),
            None => (ptr::null_mut(), 0, 0),
        };
        let (ev_ptr, sig_val) = match fence_event {
            Some((ev, v)) => (ev.raw.as_ptr(), v),
            None => (ptr::null_mut(), 0),
        };
        let (err_cb, err_ctx) = match on_error {
            Some((cb, ctx)) => (Some(cb), ctx),
            None => (None, ptr::null_mut()),
        };
        let st = unsafe {
            ffi::quench_icb_execute(
                self.raw.as_ptr(),
                alloc.raw.as_ptr(),
                cb.raw.as_ptr(),
                icb.raw.as_ptr(),
                start,
                count,
                ts_ptr,
                ts_idx,
                resolve_addr,
                ev_ptr,
                sig_val,
                err_cb,
                err_ctx,
            )
        };
        QuenchError::from_status(st)
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        unsafe { ffi::quench_queue_destroy(self.raw.as_ptr()) };
    }
}

pub struct CommandAllocator {
    raw: NonNull<QuenchAllocator>,
}

unsafe impl Send for CommandAllocator {}

impl CommandAllocator {
    /// Reset internal command allocator heaps.
    ///
    /// Caller MUST guarantee `shared_event.signaled_value() >= frame_fence` before resetting.
    pub fn reset(&self) -> Result<(), QuenchError> {
        let st = unsafe { ffi::quench_allocator_reset(self.raw.as_ptr()) };
        QuenchError::from_status(st)
    }

    pub fn allocated_bytes(&self) -> u64 {
        unsafe { ffi::quench_allocator_allocated_bytes(self.raw.as_ptr()) }
    }
}

impl Drop for CommandAllocator {
    fn drop(&mut self) {
        unsafe { ffi::quench_allocator_destroy(self.raw.as_ptr()) };
    }
}

pub struct CommandBuffer {
    raw: NonNull<QuenchCmdBuf>,
}

unsafe impl Send for CommandBuffer {}

impl CommandBuffer {
    #[inline]
    pub fn raw_ptr(&self) -> *mut QuenchCmdBuf {
        self.raw.as_ptr()
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        unsafe { ffi::quench_cmdbuf_destroy(self.raw.as_ptr()) };
    }
}

// ============================================================================
// Buffers & Heaps
// ============================================================================

pub struct Buffer {
    raw: NonNull<QuenchBuffer>,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    #[inline]
    pub fn raw_ptr(&self) -> *mut QuenchBuffer {
        self.raw.as_ptr()
    }

    #[inline]
    pub fn gpu_address(&self) -> u64 {
        unsafe { ffi::quench_buffer_gpu_address(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        unsafe { ffi::quench_buffer_length(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn allocated_size(&self) -> u64 {
        unsafe { ffi::quench_buffer_allocated_size(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn contents_ptr(&self) -> *mut u8 {
        unsafe { ffi::quench_buffer_contents(self.raw.as_ptr()).cast::<u8>() }
    }

    /// View buffer contents as a byte slice (caller guarantees GPU is not concurrently writing).
    pub fn as_bytes(&self) -> &[u8] {
        let ptr = self.contents_ptr();
        let len = self.len();
        assert!(!ptr.is_null());
        // SAFETY: shared Metal buffer backing memory is valid for `len` bytes.
        unsafe { slice::from_raw_parts(ptr, len) }
    }

    /// View buffer contents as a mutable byte slice (caller guarantees GPU is not concurrently accessing).
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let ptr = self.contents_ptr();
        let len = self.len();
        assert!(!ptr.is_null());
        // SAFETY: exclusive `&mut self` and shared Metal buffer backing memory.
        unsafe { slice::from_raw_parts_mut(ptr, len) }
    }

    /// Write typed POD slice at byte offset 0.
    pub fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<(), QuenchError> {
        let byte_len = std::mem::size_of_val(data);
        if byte_len > self.len() {
            return Err(QuenchError::InvalidArg(format!(
                "write_slice overflow: {byte_len} > {}",
                self.len()
            )));
        }
        // SAFETY: T is Copy, destination has >= byte_len bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                self.contents_ptr(),
                byte_len,
            );
        }
        Ok(())
    }

    /// Read typed POD slice from byte offset 0.
    pub fn read_vec<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>, QuenchError> {
        let byte_len = count * std::mem::size_of::<T>();
        if byte_len > self.len() {
            return Err(QuenchError::InvalidArg(format!(
                "read_vec overflow: {byte_len} > {}",
                self.len()
            )));
        }
        let mut out = vec![T::default(); count];
        // SAFETY: T is Copy, source has >= byte_len bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                self.contents_ptr(),
                out.as_mut_ptr().cast::<u8>(),
                byte_len,
            );
        }
        Ok(out)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { ffi::quench_buffer_destroy(self.raw.as_ptr()) };
    }
}

pub struct Heap {
    raw: NonNull<QuenchHeap>,
}

unsafe impl Send for Heap {}

impl Heap {
    pub fn allocated_bytes(&self) -> u64 {
        unsafe { ffi::quench_heap_allocated_bytes(self.raw.as_ptr()) }
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        unsafe { ffi::quench_heap_destroy(self.raw.as_ptr()) };
    }
}

// ============================================================================
// Tensors
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum TensorDataType {
    Float32 = 0,
    Float16 = 1,
    BFloat16 = 2,
    Int8 = 3,
    UInt8 = 4,
    Int16 = 5,
    UInt16 = 6,
    Int32 = 7,
    UInt32 = 8,
    Int4 = 9,
    UInt4 = 10,
    Int2 = 11,
    UInt2 = 12,
    MetalFp4E2M1 = 13,
    MetalFp8E4M3 = 14,
    MetalFp8E5M2 = 15,
    MetalFp8UE8M0 = 16,
}

pub struct TensorDesc<'a> {
    pub data_type: TensorDataType,
    pub dimensions: &'a [i64],
    pub strides: &'a [i64],
    pub data_buffer: &'a Buffer,
    pub data_offset: u64,
    pub scales_plane: Option<(&'a Buffer, u64)>,
}

pub struct Tensor {
    raw: NonNull<QuenchTensor>,
}

unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}

impl Tensor {
    #[inline]
    pub fn resource_id(&self) -> u64 {
        unsafe { ffi::quench_tensor_resource_id(self.raw.as_ptr()) }
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        unsafe { ffi::quench_tensor_destroy(self.raw.as_ptr()) };
    }
}

// ============================================================================
// ResidencySet, SharedEvent, CounterHeap
// ============================================================================

pub struct ResidencySet {
    raw: NonNull<QuenchResidencySet>,
}

unsafe impl Send for ResidencySet {}

impl ResidencySet {
    pub fn add_buffers(&self, bufs: &[&Buffer]) -> Result<(), QuenchError> {
        let ptrs: Vec<*mut QuenchBuffer> = bufs.iter().map(|b| b.raw.as_ptr()).collect();
        let st =
            unsafe { ffi::quench_residency_add_buffers(self.raw.as_ptr(), ptrs.as_ptr(), ptrs.len()) };
        QuenchError::from_status(st)
    }

    pub fn add_tensors(&self, tensors: &[&Tensor]) -> Result<(), QuenchError> {
        let ptrs: Vec<*mut QuenchTensor> = tensors.iter().map(|t| t.raw.as_ptr()).collect();
        let st =
            unsafe { ffi::quench_residency_add_tensors(self.raw.as_ptr(), ptrs.as_ptr(), ptrs.len()) };
        QuenchError::from_status(st)
    }

    pub fn add_pipelines(&self, pipelines: &[&Pipeline]) -> Result<(), QuenchError> {
        let ptrs: Vec<*mut QuenchPipeline> = pipelines.iter().map(|p| p.raw.as_ptr()).collect();
        let st = unsafe {
            ffi::quench_residency_add_pipelines(self.raw.as_ptr(), ptrs.as_ptr(), ptrs.len())
        };
        QuenchError::from_status(st)
    }

    pub fn add_icbs(&self, icbs: &[&IndirectCommandBuffer]) -> Result<(), QuenchError> {
        let ptrs: Vec<*mut QuenchIndirectCommandBuffer> =
            icbs.iter().map(|i| i.raw.as_ptr()).collect();
        let st =
            unsafe { ffi::quench_residency_add_icbs(self.raw.as_ptr(), ptrs.as_ptr(), ptrs.len()) };
        QuenchError::from_status(st)
    }

    pub fn commit(&self) -> Result<(), QuenchError> {
        let st = unsafe { ffi::quench_residency_commit(self.raw.as_ptr()) };
        QuenchError::from_status(st)
    }

    pub fn request_residency(&self) -> Result<(), QuenchError> {
        let st = unsafe { ffi::quench_residency_request(self.raw.as_ptr()) };
        QuenchError::from_status(st)
    }

    pub fn end_residency(&self) -> Result<(), QuenchError> {
        let st = unsafe { ffi::quench_residency_end(self.raw.as_ptr()) };
        QuenchError::from_status(st)
    }

    pub fn allocated_bytes(&self) -> u64 {
        unsafe { ffi::quench_residency_allocated_bytes(self.raw.as_ptr()) }
    }
}

impl Drop for ResidencySet {
    fn drop(&mut self) {
        unsafe { ffi::quench_residency_destroy(self.raw.as_ptr()) };
    }
}

pub struct SharedEvent {
    raw: NonNull<QuenchSharedEvent>,
}

unsafe impl Send for SharedEvent {}
unsafe impl Sync for SharedEvent {}

impl SharedEvent {
    #[inline]
    pub fn signaled_value(&self) -> u64 {
        unsafe { ffi::quench_shared_event_signaled_value(self.raw.as_ptr()) }
    }

    pub fn wait(&self, value: u64, timeout_ms: u64) -> Result<(), QuenchError> {
        let st = unsafe { ffi::quench_shared_event_wait(self.raw.as_ptr(), value, timeout_ms) };
        QuenchError::from_status(st)
    }
}

impl Drop for SharedEvent {
    fn drop(&mut self) {
        unsafe { ffi::quench_shared_event_destroy(self.raw.as_ptr()) };
    }
}

pub struct CounterHeap {
    raw: NonNull<QuenchCounterHeap>,
}

unsafe impl Send for CounterHeap {}

impl CounterHeap {
    pub fn resolve_cpu(&self, start_idx: u32, count: u32) -> Result<Vec<u64>, QuenchError> {
        let mut out = vec![0u64; count as usize];
        let st = unsafe {
            ffi::quench_counter_heap_resolve_cpu(
                self.raw.as_ptr(),
                start_idx,
                count,
                out.as_mut_ptr(),
            )
        };
        QuenchError::from_status(st)?;
        Ok(out)
    }
}

impl Drop for CounterHeap {
    fn drop(&mut self) {
        unsafe { ffi::quench_counter_heap_destroy(self.raw.as_ptr()) };
    }
}

// ============================================================================
// Compiler, Library, Archive, Pipeline, IndirectCommandBuffer
// ============================================================================

pub struct Compiler {
    raw: NonNull<QuenchCompiler>,
}

unsafe impl Send for Compiler {}

impl Compiler {
    pub fn compile_library(
        &self,
        msl_source: &str,
        include_dir: Option<&Path>,
    ) -> Result<Library, QuenchError> {
        let inc_c = match include_dir {
            Some(p) => {
                let s = p.to_str().ok_or_else(|| {
                    QuenchError::InvalidArg("include_dir is not valid UTF-8".to_string())
                })?;
                Some(c_string(s, "include_dir")?)
            }
            None => None,
        };
        let mut ptr: *mut QuenchLibrary = ptr::null_mut();
        let st = unsafe {
            ffi::quench_compiler_compile_library(
                self.raw.as_ptr(),
                msl_source.as_ptr().cast::<c_char>(),
                msl_source.len(),
                inc_c.as_ref().map(|c| c.as_ptr()).unwrap_or(ptr::null()),
                &mut ptr,
            )
        };
        QuenchError::from_status(st)?;
        Ok(Library {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn build_pipeline(
        &self,
        lib: &Library,
        fn_name: &str,
        archive_label: &str,
        req_threads_x: u32,
        support_icb: bool,
    ) -> Result<Pipeline, QuenchError> {
        let c_fn = c_string(fn_name, "fn_name")?;
        let c_lbl = c_string(archive_label, "archive_label")?;
        let mut ptr: *mut QuenchPipeline = ptr::null_mut();
        let st = unsafe {
            ffi::quench_compiler_build_pipeline(
                self.raw.as_ptr(),
                lib.raw.as_ptr(),
                c_fn.as_ptr(),
                c_lbl.as_ptr(),
                req_threads_x,
                support_icb,
                &mut ptr,
            )
        };
        QuenchError::from_status(st)?;
        Ok(Pipeline {
            raw: NonNull::new(ptr).unwrap(),
        })
    }

    pub fn flush_archive(&self, path: impl AsRef<Path>) -> Result<(), QuenchError> {
        let s = path.as_ref().to_str().ok_or_else(|| {
            QuenchError::InvalidArg("archive path is not valid UTF-8".to_string())
        })?;
        let c_path = c_string(s, "archive_path")?;
        let st = unsafe { ffi::quench_compiler_flush_archive(self.raw.as_ptr(), c_path.as_ptr()) };
        QuenchError::from_status(st)
    }
}

impl Drop for Compiler {
    fn drop(&mut self) {
        unsafe { ffi::quench_compiler_destroy(self.raw.as_ptr()) };
    }
}

pub struct Library {
    raw: NonNull<QuenchLibrary>,
}

unsafe impl Send for Library {}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { ffi::quench_library_destroy(self.raw.as_ptr()) };
    }
}

pub struct Archive {
    raw: NonNull<QuenchArchive>,
}

unsafe impl Send for Archive {}

impl Archive {
    pub fn load_pipeline(
        &self,
        fn_name: &str,
        archive_label: &str,
        req_threads_x: u32,
        support_icb: bool,
    ) -> Result<Pipeline, QuenchError> {
        let c_fn = c_string(fn_name, "fn_name")?;
        let c_lbl = c_string(archive_label, "archive_label")?;
        let mut ptr: *mut QuenchPipeline = ptr::null_mut();
        let st = unsafe {
            ffi::quench_archive_load_pipeline(
                self.raw.as_ptr(),
                c_fn.as_ptr(),
                c_lbl.as_ptr(),
                req_threads_x,
                support_icb,
                &mut ptr,
            )
        };
        QuenchError::from_status(st)?;
        Ok(Pipeline {
            raw: NonNull::new(ptr).unwrap(),
        })
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        unsafe { ffi::quench_archive_destroy(self.raw.as_ptr()) };
    }
}

pub struct Pipeline {
    raw: NonNull<QuenchPipeline>,
}

unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}

impl Pipeline {
    #[inline]
    pub fn raw_ptr(&self) -> *mut QuenchPipeline {
        self.raw.as_ptr()
    }

    pub fn max_total_threads(&self) -> u32 {
        unsafe { ffi::quench_pipeline_max_total_threads(self.raw.as_ptr()) }
    }

    pub fn simd_width(&self) -> u32 {
        unsafe { ffi::quench_pipeline_simd_width(self.raw.as_ptr()) }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe { ffi::quench_pipeline_destroy(self.raw.as_ptr()) };
    }
}

pub struct IndirectCommandBuffer {
    raw: NonNull<QuenchIndirectCommandBuffer>,
}

unsafe impl Send for IndirectCommandBuffer {}

impl IndirectCommandBuffer {
    pub fn encode(&self, batch: &IcbBatch) -> Result<(), QuenchError> {
        let st = unsafe {
            ffi::quench_icb_encode(
                self.raw.as_ptr(),
                batch.ops().as_ptr(),
                batch.ops().len(),
                batch.bindings().as_ptr(),
                batch.bindings().len(),
            )
        };
        QuenchError::from_status(st)
    }
}

impl Drop for IndirectCommandBuffer {
    fn drop(&mut self) {
        unsafe { ffi::quench_icb_destroy(self.raw.as_ptr()) };
    }
}

/// Convert raw GPU counter-heap tick delta into microseconds using `timestamp_frequency_hz`.
#[inline]
pub fn ticks_to_us(delta_ticks: u64, timestamp_frequency_hz: u64) -> f64 {
    if timestamp_frequency_hz == 0 {
        return 0.0;
    }
    (delta_ticks as f64) * 1e6 / (timestamp_frequency_hz as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::QuenchStatus;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use superalloy_flux::{DirectFile, MappedRegion, PAGE_SIZE_BYTES};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_file(tag: &str) -> std::path::PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "superalloy_quench_test_{}_{}_{}.bin",
            std::process::id(),
            tag,
            n
        ))
    }

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn device_capabilities_metal4() {
        let dev = Device::open(0).expect("Metal 4 device must open on M5 Pro");
        let info = dev.info().expect("device info");
        assert!(info.supports_metal4);
        assert!(info.supports_apple10_nax);
        assert!(info.recommended_max_working_set_bytes > 0);
        assert!(info.max_buffer_length > 0);
        assert!(info.timestamp_frequency_hz > 0);
        assert_eq!(dev.counter_heap_entry_size(), 8);
    }

    #[test]
    fn multiplane_ue8m0_tensor_validation_and_creation() {
        let dev = Device::open(0).expect("device");
        let n_rows = 64i64;
        let k_dim = 2880i64;
        let s_elems = 3072i64; // align_up(2880, 256) -> 1536 bytes (multiple of 128 B)
        let data_bytes = (n_rows as usize) * (s_elems as usize) / 2;
        let scale_bytes = (n_rows as usize) * (s_elems as usize) / 32;

        let data_buf = dev.alloc_buffer(data_bytes + 256).expect("data_buf");
        let scales_buf = dev.alloc_buffer(scale_bytes + 256).expect("scales_buf");

        // Valid multi-plane UE8M0 MXFP4 tensor (K=2880, S=3072)
        let tensor = dev
            .create_tensor(&TensorDesc {
                data_type: TensorDataType::MetalFp4E2M1,
                dimensions: &[k_dim, n_rows],
                strides: &[1, s_elems],
                data_buffer: &data_buf,
                data_offset: 128,
                scales_plane: Some((&scales_buf, 128)),
            })
            .expect("valid UE8M0 multi-plane tensor must succeed");
        assert_ne!(tensor.resource_id(), 0);

        // Invalid K % 32 != 0 must be rejected
        assert!(dev
            .create_tensor(&TensorDesc {
                data_type: TensorDataType::MetalFp4E2M1,
                dimensions: &[2881, n_rows],
                strides: &[1, s_elems],
                data_buffer: &data_buf,
                data_offset: 0,
                scales_plane: Some((&scales_buf, 0)),
            })
            .is_err());

        // Invalid unaligned stride (not multiple of 128 B -> 2880 * 4b = 1440 B, 1440 % 128 != 0)
        assert!(dev
            .create_tensor(&TensorDesc {
                data_type: TensorDataType::MetalFp4E2M1,
                dimensions: &[k_dim, n_rows],
                strides: &[1, k_dim],
                data_buffer: &data_buf,
                data_offset: 0,
                scales_plane: Some((&scales_buf, 0)),
            })
            .is_err());

        // Invalid unaligned data_offset (64 B instead of 128 B)
        assert!(dev
            .create_tensor(&TensorDesc {
                data_type: TensorDataType::MetalFp4E2M1,
                dimensions: &[k_dim, n_rows],
                strides: &[1, s_elems],
                data_buffer: &data_buf,
                data_offset: 64,
                scales_plane: Some((&scales_buf, 0)),
            })
            .is_err());
    }

    #[test]
    fn compute_copy_fill_timestamps_and_feedback_cb() {
        let dev = Device::open(0).expect("device");
        let info = dev.info().expect("info");
        let queue = dev.create_queue("test.queue").expect("queue");
        let alloc = dev.create_allocator("test.alloc").expect("alloc");
        let cb0 = dev.create_command_buffer("test.cb0").expect("cb0");
        let cb1 = dev.create_command_buffer("test.cb1").expect("cb1");
        let ev = dev.create_shared_event(0).expect("ev");
        let ts_heap = dev.create_counter_heap(4, "test.ts").expect("ts");

        let msl = r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void vec_scale_add(
                device const float* a [[buffer(0)]],
                device const float* b [[buffer(1)]],
                device float* out [[buffer(2)]],
                uint tid [[thread_position_in_grid]])
            {
                out[tid] = a[tid] * 2.0f + b[tid];
            }
        "#;
        let comp = dev.create_compiler(false).expect("compiler");
        let lib = comp.compile_library(msl, None).expect("compile");
        let pso = comp
            .build_pipeline(&lib, "vec_scale_add", "vec_scale_add", 0, false)
            .expect("pso");

        let n = 1024usize;
        let mut a = dev.alloc_buffer(n * 4).expect("a");
        let mut b = dev.alloc_buffer(n * 4).expect("b");
        let c = dev.alloc_buffer(n * 4).expect("c");
        let d = dev.alloc_buffer(n * 4).expect("d");
        let ts_buf = dev.alloc_buffer(64).expect("ts_buf");

        let a_vals: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b_vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5).collect();
        a.write_slice(&a_vals).unwrap();
        b.write_slice(&b_vals).unwrap();

        let res = dev.create_residency_set(8, "test.res").expect("res");
        res.add_buffers(&[&a, &b, &c, &d, &ts_buf]).unwrap();
        res.commit().unwrap();
        queue.add_residency_set(&res).unwrap();

        // Program: fill d -> compute c = 2a + b -> barrier -> copy c -> d (split across 2 CBs!)
        let mut prog = Program::new();
        prog.push_buffer_fill(&d, 0, (n * 4) as u32, 0xA5, BarrierMode::None);
        prog.push_dispatch(
            0,
            [(n / 64) as u32, 1, 1],
            [64, 1, 1],
            0,
            BarrierMode::DeviceFlush,
            &[
                ArgBinding::buffer(0, &a, 0),
                ArgBinding::buffer(1, &b, 0),
                ArgBinding::buffer(2, &c, 0),
            ],
        );
        prog.push_buffer_copy(&c, 0, &d, 0, (n * 4) as u32, BarrierMode::DeviceFlush);

        let had_err = AtomicBool::new(false);
        extern "C" fn err_cb(_st: QuenchStatus, _msg: *const c_char, ctx: *mut c_void) {
            let flag = unsafe { &*(ctx as *const AtomicBool) };
            flag.store(true, Ordering::SeqCst);
        }

        queue
            .submit_program(
                &alloc,
                &[&cb0, &cb1],
                2,
                &[&pso],
                &prog,
                Some((&ts_heap, 0, ts_buf.gpu_address())),
                Some((&ev, 1)),
                Some((err_cb, (&had_err as *const AtomicBool) as *mut c_void)),
            )
            .expect("submit_program");

        ev.wait(1, 5_000).expect("event wait");
        assert!(!had_err.load(Ordering::SeqCst));

        let d_out: Vec<f32> = d.read_vec(n).unwrap();
        for i in 0..n {
            let expected = a_vals[i] * 2.0 + b_vals[i];
            assert_eq!(d_out[i], expected, "mismatch at index {i}");
        }

        let ts_gpu: Vec<u64> = ts_buf.read_vec(2).unwrap();
        let ts_cpu = ts_heap.resolve_cpu(0, 2).unwrap();
        assert!(ts_gpu[1] >= ts_gpu[0]);
        assert!(ts_cpu[1] >= ts_cpu[0]);
        let us = ticks_to_us(ts_gpu[1] - ts_gpu[0], info.timestamp_frequency_hz);
        assert!(us >= 0.0 && us < 1_000_000.0);
    }

    #[test]
    fn nocopy_mmap_gpu_read_checksum_and_alignment_guard() {
        let dev = Device::open(0).expect("device");
        let queue = dev.create_queue("mmap.queue").expect("queue");
        let alloc = dev.create_allocator("mmap.alloc").expect("alloc");
        let cb = dev.create_command_buffer("mmap.cb").expect("cb");
        let ev = dev.create_shared_event(0).expect("ev");

        // Alignment check: unaligned pointer must be rejected
        let mut unaligned = [0u8; 32768];
        let bad_ptr = unsafe { unaligned.as_mut_ptr().add(16).cast::<c_void>() };
        assert!(unsafe { dev.wrap_buffer_nocopy(bad_ptr, PAGE_SIZE_BYTES, None, ptr::null_mut()) }.is_err());

        // Create 1 MiB file filled with deterministic u32 values
        let path = temp_file("mmap_gpu");
        let _cleanup = Cleanup(path.clone());
        let n_words = 256 * 1024usize;
        let total_bytes = n_words * 4;
        assert_eq!(total_bytes % PAGE_SIZE_BYTES, 0);

        let mut raw_bytes = vec![0u8; total_bytes];
        let mut cpu_sum: u64 = 0;
        for i in 0..n_words {
            let v = ((i as u32).wrapping_mul(2654435761)) ^ 0xA5A5_5A5A;
            raw_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            cpu_sum = cpu_sum.wrapping_add(v as u64);
        }
        {
            let df = DirectFile::create_readwrite(&path).unwrap();
            df.pwrite_exact(0, &raw_bytes).unwrap();
            df.sync_data().unwrap();
        }

        let df_ro = DirectFile::open_readonly(&path).unwrap();
        let region = MappedRegion::map_file_readonly(df_ro.as_file(), 0, total_bytes).unwrap();

        // Keep region alive while GPU reads it, then verify release_page_cache() after GPU finishes
        let mapped_buf = unsafe {
            dev.wrap_buffer_nocopy(region.as_void_ptr(), region.len(), None, ptr::null_mut())
                .expect("wrap_buffer_nocopy on 16 KiB mmap")
        };
        let out_partials = dev.alloc_buffer(1024 * 8).expect("partials");

        let msl = r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void reduce_u32_sum(
                device const uint* data [[buffer(0)]],
                device ulong* partials [[buffer(1)]],
                uint tid [[thread_position_in_grid]],
                uint tgid [[threadgroup_position_in_grid]],
                uint lid [[thread_position_in_threadgroup]],
                uint tgs [[threads_per_threadgroup]])
            {
                threadgroup ulong smem[256];
                smem[lid] = ulong(data[tid]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = tgs >> 1; s > 0; s >>= 1) {
                    if (lid < s) smem[lid] += smem[lid + s];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (lid == 0) partials[tgid] = smem[0];
            }
        "#;
        let comp = dev.create_compiler(false).unwrap();
        let lib = comp.compile_library(msl, None).unwrap();
        let pso = comp
            .build_pipeline(&lib, "reduce_u32_sum", "reduce_u32_sum", 0, false)
            .unwrap();

        let res = dev.create_residency_set(4, "mmap.res").unwrap();
        res.add_buffers(&[&mapped_buf, &out_partials]).unwrap();
        res.commit().unwrap();
        queue.add_residency_set(&res).unwrap();

        let num_groups = (n_words / 256) as u32;
        let mut prog = Program::new();
        prog.push_dispatch(
            0,
            [num_groups, 1, 1],
            [256, 1, 1],
            0,
            BarrierMode::None,
            &[
                ArgBinding::buffer(0, &mapped_buf, 0),
                ArgBinding::buffer(1, &out_partials, 0),
            ],
        );
        queue
            .submit_program(&alloc, &[&cb], 0, &[&pso], &prog, None, Some((&ev, 1)), None)
            .unwrap();
        ev.wait(1, 5_000).unwrap();

        let partials: Vec<u64> = out_partials.read_vec(num_groups as usize).unwrap();
        let gpu_sum: u64 = partials.into_iter().fold(0u64, |acc, x| acc.wrapping_add(x));
        assert_eq!(gpu_sum, cpu_sum, "zero-copy mmap GPU checksum must match CPU");

        // Drop Metal buffer & residency before releasing page cache
        queue.remove_residency_set(&res).unwrap();
        drop(res);
        drop(mapped_buf);
        region
            .release_page_cache()
            .expect("msync(MS_INVALIDATE) page-cache release must succeed");
    }

    #[test]
    fn icb_encode_optimize_and_execute() {
        let dev = Device::open(0).expect("device");
        let queue = dev.create_queue("icb.queue").expect("queue");
        let alloc = dev.create_allocator("icb.alloc").expect("alloc");
        let cb = dev.create_command_buffer("icb.cb").expect("cb");
        let ev = dev.create_shared_event(0).expect("ev");

        let msl = r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void add_one(
                device uint* buf [[buffer(0)]],
                uint tid [[thread_position_in_grid]])
            {
                buf[tid] += 1u;
            }
        "#;
        let comp = dev.create_compiler(false).unwrap();
        let lib = comp.compile_library(msl, None).unwrap();
        let pso = comp
            .build_pipeline(&lib, "add_one", "add_one_icb", 0, true)
            .unwrap();

        let mut buf = dev.alloc_buffer(256 * 4).unwrap();
        buf.write_slice(&vec![0u32; 256]).unwrap();

        let icb = dev.create_icb(10, 4, false, false).unwrap();
        let mut batch = IcbBatch::with_capacity(10, 10);
        for i in 0..10u32 {
            batch.push_dispatch(
                i,
                &pso,
                [4, 1, 1],
                [64, 1, 1],
                0,
                if i > 0 { BarrierMode::DeviceFlush } else { BarrierMode::None },
                &[(0, &buf, 0)],
            );
        }
        icb.encode(&batch).unwrap();

        let res = dev.create_residency_set(8, "icb.res").unwrap();
        res.add_buffers(&[&buf]).unwrap();
        res.add_pipelines(&[&pso]).unwrap();
        res.add_icbs(&[&icb]).unwrap();
        res.commit().unwrap();
        queue.add_residency_set(&res).unwrap();

        queue
            .optimize_icb(&alloc, &cb, &icb, 0, 10, Some((&ev, 1)))
            .unwrap();
        ev.wait(1, 5_000).unwrap();
        alloc.reset().unwrap();

        queue
            .execute_icb(&alloc, &cb, &icb, 0, 10, None, Some((&ev, 2)), None)
            .unwrap();
        ev.wait(2, 5_000).unwrap();

        let out: Vec<u32> = buf.read_vec(256).unwrap();
        assert!(out.iter().all(|&v| v == 10), "expected 10 increments, got {:?}", &out[..4]);
    }
}
