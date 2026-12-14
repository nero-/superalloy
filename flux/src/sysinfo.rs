use std::ffi::CString;
use std::io;
use std::mem;
use std::ptr;

use serde::Serialize;

use crate::error::FluxError;
use crate::mmap::system_page_size;

/// Host hardware and macOS build metadata gathered via Darwin `sysctlbyname`.
#[derive(Debug, Clone, Serialize)]
pub struct HostInfo {
    pub physical_memory_bytes: u64,
    pub page_size_bytes: usize,
    pub cpu_logical_cores: u32,
    pub cpu_physical_cores: u32,
    pub p_core_count: u32,
    pub e_core_count: u32,
    pub cpu_brand: String,
    pub hw_model: String,
    pub macos_product_version: String,
    pub macos_build: String,
    pub kernel_release: String,
}

impl HostInfo {
    /// Probe the local macOS host via `sysctlbyname`.
    pub fn probe() -> Result<Self, FluxError> {
        Ok(Self {
            physical_memory_bytes: sysctl_u64("hw.memsize")?,
            page_size_bytes: system_page_size(),
            cpu_logical_cores: sysctl_u32("hw.logicalcpu")?,
            cpu_physical_cores: sysctl_u32("hw.physicalcpu")?,
            p_core_count: sysctl_u32("hw.perflevel0.physicalcpu").unwrap_or(0),
            e_core_count: sysctl_u32("hw.perflevel1.physicalcpu").unwrap_or(0),
            cpu_brand: sysctl_string("machdep.cpu.brand_string")
                .unwrap_or_else(|_| "Apple Silicon".to_string()),
            hw_model: sysctl_string("hw.model").unwrap_or_else(|_| "unknown".to_string()),
            macos_product_version: sysctl_string("kern.osproductversion")
                .unwrap_or_else(|_| "unknown".to_string()),
            macos_build: sysctl_string("kern.osversion")?,
            kernel_release: sysctl_string("kern.osrelease")?,
        })
    }
}

pub fn sysctl_u64(name: &'static str) -> Result<u64, FluxError> {
    let c_name = CString::new(name).map_err(|_| FluxError::InvalidArg {
        op: "sysctl_u64",
        detail: format!("sysctl name `{name}` contains NUL"),
    })?;
    let mut val: u64 = 0;
    let mut size = mem::size_of::<u64>();
    // SAFETY: c_name is NUL-terminated; val has size `size`.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            (&mut val as *mut u64).cast(),
            &mut size,
            ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(FluxError::Sysctl {
            name,
            source: io::Error::last_os_error(),
        });
    }
    Ok(val)
}

pub fn sysctl_u32(name: &'static str) -> Result<u32, FluxError> {
    let c_name = CString::new(name).map_err(|_| FluxError::InvalidArg {
        op: "sysctl_u32",
        detail: format!("sysctl name `{name}` contains NUL"),
    })?;
    let mut val: u32 = 0;
    let mut size = mem::size_of::<u32>();
    // SAFETY: c_name is NUL-terminated; val has size `size`.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            (&mut val as *mut u32).cast(),
            &mut size,
            ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(FluxError::Sysctl {
            name,
            source: io::Error::last_os_error(),
        });
    }
    Ok(val)
}

pub fn sysctl_string(name: &'static str) -> Result<String, FluxError> {
    let c_name = CString::new(name).map_err(|_| FluxError::InvalidArg {
        op: "sysctl_string",
        detail: format!("sysctl name `{name}` contains NUL"),
    })?;
    let mut size: usize = 0;
    // SAFETY: probing required buffer size with null output pointer.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            ptr::null_mut(),
            &mut size,
            ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(FluxError::Sysctl {
            name,
            source: io::Error::last_os_error(),
        });
    }
    if size == 0 {
        return Ok(String::new());
    }
    let mut buf = vec![0u8; size];
    // SAFETY: buf has `size` writable bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut size,
            ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(FluxError::Sysctl {
            name,
            source: io::Error::last_os_error(),
        });
    }
    buf.truncate(size);
    while buf.last() == Some(&0) {
        buf.pop();
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

// Mach task_info(MACH_TASK_BASIC_INFO) for exact current process RSS on macOS.
const MACH_TASK_BASIC_INFO: u32 = 20;

#[repr(C)]
#[derive(Default)]
struct TimeValue {
    seconds: i32,
    microseconds: i32,
}

#[repr(C)]
#[derive(Default)]
struct MachTaskBasicInfo {
    virtual_size: u64,
    resident_size: u64,
    resident_size_max: u64,
    user_time: TimeValue,
    system_time: TimeValue,
    policy: i32,
    suspend_count: i32,
}

unsafe extern "C" {
    static mach_task_self_: u32;
    fn task_info(
        target_task: u32,
        flavor: u32,
        task_info_out: *mut i32,
        task_info_out_cnt: *mut u32,
    ) -> i32;
}

/// Return current process resident set size (RSS) in bytes via Mach `MACH_TASK_BASIC_INFO`.
pub fn process_rss_bytes() -> Result<u64, FluxError> {
    let mut info = MachTaskBasicInfo::default();
    let mut count = (mem::size_of::<MachTaskBasicInfo>() / mem::size_of::<u32>()) as u32;
    // SAFETY: mach_task_self_ is the current task port; info matches MACH_TASK_BASIC_INFO layout.
    let kr = unsafe {
        task_info(
            mach_task_self_,
            MACH_TASK_BASIC_INFO,
            (&mut info as *mut MachTaskBasicInfo).cast::<i32>(),
            &mut count,
        )
    };
    if kr != 0 {
        return Err(FluxError::Io {
            op: "task_info(MACH_TASK_BASIC_INFO)",
            source: io::Error::from_raw_os_error(kr),
        });
    }
    Ok(info.resident_size)
}
