use crate::ffi::{QuenchArgBinding, QuenchIcbBufferBinding, QuenchIcbOpDesc, QuenchOpDesc};
use crate::{Buffer, Pipeline, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArgKind {
    GpuAddress = 0,
    ResourceId = 1,
    BufferHandle = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum OpType {
    ComputeDispatch = 0,
    BufferCopy = 1,
    BufferFill = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum BarrierMode {
    None = 0,
    ExecOnly = 1,
    DeviceFlush = 2,
}

/// Safe Rust wrapper around the flat `(QuenchOpDesc, QuenchArgBinding)` program buffers
/// consumed in a single FFI call by `quench_submit_program`.
#[derive(Debug, Default, Clone)]
pub struct Program {
    ops: Vec<QuenchOpDesc>,
    bindings: Vec<QuenchArgBinding>,
}

impl Program {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(n_ops: usize, n_bindings: usize) -> Self {
        Self {
            ops: Vec::with_capacity(n_ops),
            bindings: Vec::with_capacity(n_bindings),
        }
    }

    pub fn clear(&mut self) {
        self.ops.clear();
        self.bindings.clear();
    }

    pub fn ops(&self) -> &[QuenchOpDesc] {
        &self.ops
    }

    pub fn bindings(&self) -> &[QuenchArgBinding] {
        &self.bindings
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Append all ops and bindings from `base` into `self` with zero per-op allocations,
    /// overriding `barrier_before` on the first appended op so preceding staged copies flush
    /// before `base` executes.
    pub fn append_program_with_first_barrier(
        &mut self,
        base: &Program,
        first_barrier: BarrierMode,
    ) {
        if base.ops.is_empty() {
            return;
        }
        let base_binding_offset = self.bindings.len() as u32;
        self.bindings.extend_from_slice(&base.bindings);
        self.ops.reserve(base.ops.len());
        for (i, op) in base.ops.iter().enumerate() {
            let mut shifted = *op;
            shifted.arg_offset = shifted.arg_offset.wrapping_add(base_binding_offset);
            if i == 0 {
                shifted.barrier_before = first_barrier as u16;
            }
            self.ops.push(shifted);
        }
    }

    /// Append a compute dispatch op with explicit bindings.
    pub fn push_dispatch(
        &mut self,
        pipeline_idx: u32,
        grid: [u32; 3],
        tg: [u32; 3],
        tg_mem_bytes: u32,
        barrier_before: BarrierMode,
        args: &[ArgBinding],
    ) {
        let arg_offset = self.bindings.len() as u32;
        for a in args {
            self.bindings.push(a.raw);
        }
        self.ops.push(QuenchOpDesc {
            op_type: OpType::ComputeDispatch as u32,
            pipeline_idx,
            grid,
            tg,
            tg_mem_bytes,
            arg_offset,
            arg_count: args.len() as u16,
            barrier_before: barrier_before as u16,
        });
    }

    /// Append a unified-encoder buffer copy op (`copyFromBuffer:toBuffer:`).
    pub fn push_buffer_copy(
        &mut self,
        src: &Buffer,
        src_offset: u32,
        dst: &Buffer,
        dst_offset: u32,
        size: u32,
        barrier_before: BarrierMode,
    ) {
        let arg_offset = self.bindings.len() as u32;
        self.bindings.push(QuenchArgBinding {
            slot: 0,
            kind: ArgKind::BufferHandle as u8,
            _pad: 0,
            value: src.raw_ptr() as usize as u64,
        });
        self.bindings.push(QuenchArgBinding {
            slot: 1,
            kind: ArgKind::BufferHandle as u8,
            _pad: 0,
            value: dst.raw_ptr() as usize as u64,
        });
        self.ops.push(QuenchOpDesc {
            op_type: OpType::BufferCopy as u32,
            pipeline_idx: 0,
            grid: [size, src_offset, dst_offset],
            tg: [1, 1, 1],
            tg_mem_bytes: 0,
            arg_offset,
            arg_count: 2,
            barrier_before: barrier_before as u16,
        });
    }

    /// Append a unified-encoder buffer fill op (`fillBuffer:range:value:`).
    pub fn push_buffer_fill(
        &mut self,
        dst: &Buffer,
        dst_offset: u32,
        size: u32,
        byte_value: u8,
        barrier_before: BarrierMode,
    ) {
        let arg_offset = self.bindings.len() as u32;
        self.bindings.push(QuenchArgBinding {
            slot: 0,
            kind: ArgKind::BufferHandle as u8,
            _pad: 0,
            value: dst.raw_ptr() as usize as u64,
        });
        self.ops.push(QuenchOpDesc {
            op_type: OpType::BufferFill as u32,
            pipeline_idx: 0,
            grid: [size, dst_offset, byte_value as u32],
            tg: [1, 1, 1],
            tg_mem_bytes: 0,
            arg_offset,
            arg_count: 1,
            barrier_before: barrier_before as u16,
        });
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ArgBinding {
    raw: QuenchArgBinding,
}

impl ArgBinding {
    #[inline]
    pub fn gpu_address(slot: u8, gpu_address: u64) -> Self {
        Self {
            raw: QuenchArgBinding {
                slot,
                kind: ArgKind::GpuAddress as u8,
                _pad: 0,
                value: gpu_address,
            },
        }
    }

    #[inline]
    pub fn buffer(slot: u8, buf: &Buffer, byte_offset: u64) -> Self {
        Self::gpu_address(slot, buf.gpu_address() + byte_offset)
    }

    #[inline]
    pub fn tensor(slot: u8, tensor: &Tensor) -> Self {
        Self {
            raw: QuenchArgBinding {
                slot,
                kind: ArgKind::ResourceId as u8,
                _pad: 0,
                value: tensor.resource_id(),
            },
        }
    }
}

/// Builder for encoding compute commands into an `MTLIndirectCommandBuffer`.
#[derive(Debug, Default)]
pub struct IcbBatch {
    ops: Vec<QuenchIcbOpDesc>,
    bindings: Vec<QuenchIcbBufferBinding>,
}

impl IcbBatch {
    pub fn with_capacity(n_ops: usize, n_bindings: usize) -> Self {
        Self {
            ops: Vec::with_capacity(n_ops),
            bindings: Vec::with_capacity(n_bindings),
        }
    }

    pub fn push_dispatch(
        &mut self,
        cmd_index: u32,
        pipeline: &Pipeline,
        grid: [u32; 3],
        tg: [u32; 3],
        tg_mem_bytes: u32,
        barrier_before: BarrierMode,
        buffers: &[(u32, &Buffer, u64)],
    ) {
        let binding_offset = self.bindings.len() as u32;
        for &(slot, buf, offset) in buffers {
            self.bindings.push(QuenchIcbBufferBinding {
                slot,
                _pad: 0,
                buffer: buf.raw_ptr(),
                offset,
            });
        }
        self.ops.push(QuenchIcbOpDesc {
            cmd_index,
            tg_mem_bytes,
            pipeline: pipeline.raw_ptr(),
            grid,
            tg,
            binding_offset,
            binding_count: buffers.len() as u16,
            barrier_before: barrier_before as u16,
        });
    }

    pub(crate) fn ops(&self) -> &[QuenchIcbOpDesc] {
        &self.ops
    }

    pub(crate) fn bindings(&self) -> &[QuenchIcbBufferBinding] {
        &self.bindings
    }
}
