//! Hardware & OS readiness diagnostics (`superalloy doctor`) powered by `flux` + `quench`.

use serde::Serialize;
use superalloy_flux::{process_rss_bytes, verify_arm64_page_size, HostInfo};
use superalloy_quench::{Device, DeviceInfo};

use crate::error::SuperalloyError;

/// Complete Apple Silicon + Metal 4 readiness report.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub ready: bool,
    pub host: HostInfo,
    pub page_size_16k_verified: bool,
    pub process_rss_bytes: u64,
    pub device_ordinal: u32,
    pub metal_device: DeviceInfo,
    pub notes: Vec<String>,
}

/// Probe macOS host OS primitives (`flux`) and Metal 4 GPU capabilities (`quench`).
pub fn run_doctor(device_ordinal: u32) -> Result<DoctorReport, SuperalloyError> {
    let page_size_16k_verified = verify_arm64_page_size().is_ok();
    let host = HostInfo::probe()?;
    let rss = process_rss_bytes()?;
    let device = Device::open(device_ordinal)?;
    let metal_device = device.info()?;

    let mut notes = Vec::new();
    if !metal_device.supports_metal4 {
        notes.push("FAIL: GPU does not support MTLGPUFamilyMetal4".to_string());
    }
    if metal_device.supports_apple10_nax {
        notes.push("OK: MTLGPUFamilyApple10 (M5+ NAX neural accelerators) detected".to_string());
    } else {
        notes.push("INFO: Apple10 NAX not detected; pre-M5 Metal 4 fallback path".to_string());
    }
    if !page_size_16k_verified {
        notes.push("FAIL: system page size is not 16 KiB (arm64 vm_page_size)".to_string());
    }

    let ready = page_size_16k_verified && metal_device.supports_metal4;
    Ok(DoctorReport {
        ready,
        host,
        page_size_16k_verified,
        process_rss_bytes: rss,
        device_ordinal,
        metal_device,
        notes,
    })
}
