//! Native Apple Silicon hardware telemetry via `sysctl`, `ioreg`, `vm_stat`, `pmset -g therm`,
//! and optional `superalloy doctor --json` enrichment (zero NVML / zero CUDA / zero Python).

use std::path::Path;
use std::process::Command;

use serde::Deserialize;

use crate::models::GpuTelemetry;

#[derive(Clone, Debug, Default)]
pub struct SysctlInfo {
    pub hw_model: String,
    pub cpu_brand: String,
    pub memsize_bytes: u64,
    pub perf_cpu_cores: Option<u32>,
    pub eff_cpu_cores: Option<u32>,
    pub logical_cpus: Option<u32>,
    pub load_avg: Option<(f64, f64, f64)>,
}

#[derive(Clone, Debug, Default)]
pub struct IoAcceleratorStats {
    pub model: Option<String>,
    pub gpu_core_count: Option<u32>,
    pub device_utilization_pct: Option<u32>,
    pub renderer_utilization_pct: Option<u32>,
    pub tiler_utilization_pct: Option<u32>,
    pub in_use_system_memory_bytes: Option<u64>,
    pub alloc_system_memory_bytes: Option<u64>,
}

#[derive(Clone, Debug, Default)]
pub struct VmStatInfo {
    pub page_size_bytes: u64,
    pub pages_free: u64,
    pub pages_active: u64,
    pub pages_inactive: u64,
    pub pages_speculative: u64,
    pub pages_wired: u64,
    pub pages_compressor: u64,
    pub pages_purgeable: u64,
}

impl VmStatInfo {
    pub fn free_and_reclaimable_bytes(&self) -> u64 {
        (self.pages_free + self.pages_inactive + self.pages_speculative)
            .saturating_mul(self.page_size_bytes)
    }

    pub fn wired_bytes(&self) -> u64 {
        self.pages_wired.saturating_mul(self.page_size_bytes)
    }

    pub fn active_bytes(&self) -> u64 {
        self.pages_active.saturating_mul(self.page_size_bytes)
    }

    pub fn compressed_bytes(&self) -> u64 {
        self.pages_compressor.saturating_mul(self.page_size_bytes)
    }
}

#[derive(Clone, Debug, Default)]
pub struct ThermalStatus {
    pub throttled: bool,
    pub cpu_speed_limit_pct: Option<u32>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct DoctorMetalDevice {
    pub name: String,
    pub supports_metal4: bool,
    pub supports_apple10_nax: bool,
    pub recommended_max_working_set_bytes: u64,
    pub current_allocated_bytes: u64,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct DoctorJsonReport {
    pub ready: bool,
    pub page_size_16k_verified: bool,
    pub metal_device: DoctorMetalDevice,
}

#[derive(Clone, Debug, Default)]
pub struct AppleSiliconSample {
    pub sysctl: SysctlInfo,
    pub ioaccel: IoAcceleratorStats,
    pub vm_stat: VmStatInfo,
    pub thermal: ThermalStatus,
    pub doctor: Option<DoctorJsonReport>,
}

/// Samples live local Apple Silicon telemetry on macOS.
pub fn sample_local_apple_silicon(
    hostname: &str,
    superalloy_bin: Option<&Path>,
) -> Result<Vec<GpuTelemetry>, String> {
    let sample = collect_local_sample(superalloy_bin)?;
    Ok(vec![sample_to_gpu_telemetry(hostname, &sample, true)])
}

/// Collects raw structured telemetry from local `sysctl`, `ioreg`, `vm_stat`, `pmset -g therm`,
/// and optionally `superalloy doctor --json`.
pub fn collect_local_sample(superalloy_bin: Option<&Path>) -> Result<AppleSiliconSample, String> {
    let sysctl_out = run_cmd(
        "sysctl",
        &[
            "hw.model",
            "machdep.cpu.brand_string",
            "hw.memsize",
            "hw.perflevel0.physicalcpu",
            "hw.perflevel1.physicalcpu",
            "hw.ncpu",
            "vm.loadavg",
        ],
    )?;
    let sysctl = parse_sysctl_output(&sysctl_out);

    let ioaccel_out = run_cmd("ioreg", &["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        .unwrap_or_default();
    let ioaccel = parse_ioreg_ioaccelerator(&ioaccel_out);

    let vm_out = run_cmd("vm_stat", &[]).unwrap_or_default();
    let vm_stat = parse_vm_stat(&vm_out);

    let therm_out = run_cmd("pmset", &["-g", "therm"]).unwrap_or_default();
    let thermal = parse_pmset_therm(&therm_out);

    let doctor = probe_superalloy_doctor(superalloy_bin);

    Ok(AppleSiliconSample {
        sysctl,
        ioaccel,
        vm_stat,
        thermal,
        doctor,
    })
}

/// Converts a collected `AppleSiliconSample` into a `GpuTelemetry` record.
pub fn sample_to_gpu_telemetry(
    hostname: &str,
    sample: &AppleSiliconSample,
    used_by_forge: bool,
) -> GpuTelemetry {
    let chip_name = sample
        .doctor
        .as_ref()
        .map(|d| d.metal_device.name.clone())
        .filter(|s| !s.is_empty())
        .or_else(|| sample.ioaccel.model.clone())
        .or_else(|| {
            (!sample.sysctl.cpu_brand.is_empty()).then(|| sample.sysctl.cpu_brand.clone())
        })
        .unwrap_or_else(|| "Apple Silicon GPU".to_string());

    let memory_total = sample.sysctl.memsize_bytes;
    let memory_free = sample
        .vm_stat
        .free_and_reclaimable_bytes()
        .min(memory_total);
    let mem_util_pct = if memory_total > 0 {
        let used = memory_total.saturating_sub(memory_free);
        Some(((used as f64 / memory_total as f64) * 100.0).round() as u32)
    } else {
        None
    };

    let hw_model = if sample.sysctl.hw_model.is_empty() {
        "Apple Silicon".to_string()
    } else {
        sample.sysctl.hw_model.clone()
    };

    let gpu_in_use = sample
        .ioaccel
        .in_use_system_memory_bytes
        .or_else(|| {
            sample
                .doctor
                .as_ref()
                .map(|d| d.metal_device.current_allocated_bytes)
                .filter(|&b| b > 0)
        });

    let uuid = format!(
        "apple-{}-gpu0",
        hw_model.to_lowercase().replace(',', "-")
    );

    GpuTelemetry {
        host: hostname.to_string(),
        index: 0,
        uuid,
        name: chip_name,
        hardware_model: hw_model,
        gpu_core_count: sample.ioaccel.gpu_core_count,
        perf_cpu_cores: sample.sysctl.perf_cpu_cores,
        memory_total_bytes: memory_total,
        memory_free_bytes: memory_free,
        memory_wired_bytes: (sample.vm_stat.pages_wired > 0).then(|| sample.vm_stat.wired_bytes()),
        memory_active_bytes: (sample.vm_stat.pages_active > 0)
            .then(|| sample.vm_stat.active_bytes()),
        memory_compressed_bytes: (sample.vm_stat.pages_compressor > 0)
            .then(|| sample.vm_stat.compressed_bytes()),
        gpu_in_use_bytes: gpu_in_use,
        gpu_alloc_bytes: sample.ioaccel.alloc_system_memory_bytes,
        recommended_working_set_bytes: sample
            .doctor
            .as_ref()
            .map(|d| d.metal_device.recommended_max_working_set_bytes)
            .filter(|&b| b > 0),
        utilization_pct: sample.ioaccel.device_utilization_pct,
        renderer_utilization_pct: sample.ioaccel.renderer_utilization_pct,
        tiler_utilization_pct: sample.ioaccel.tiler_utilization_pct,
        memory_utilization_pct: mem_util_pct,
        supports_metal4: sample.doctor.as_ref().map(|d| d.metal_device.supports_metal4),
        supports_apple10_nax: sample
            .doctor
            .as_ref()
            .map(|d| d.metal_device.supports_apple10_nax),
        temperature_c: None,
        clock_mhz: None,
        max_clock_mhz: None,
        power_watts: None,
        throttle_reasons: sample.thermal.warnings.clone(),
        used_by_forge,
        lattice_group: None,
        lattice_rank: None,
    }
}

/// Optional `superalloy doctor --json` enrichment when the binary is explicitly provided or on PATH.
pub fn probe_superalloy_doctor(superalloy_bin: Option<&Path>) -> Option<DoctorJsonReport> {
    let bin = superalloy_bin
        .map(|p| p.as_os_str().to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("superalloy"));
    let output = Command::new(bin).args(["doctor", "--json"]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    parse_doctor_json(&text).ok()
}

pub fn parse_doctor_json(text: &str) -> Result<DoctorJsonReport, String> {
    serde_json::from_str::<DoctorJsonReport>(text.trim())
        .map_err(|e| format!("failed to parse superalloy doctor JSON: {e}"))
}

fn run_cmd(program: &str, args: &[&str]) -> Result<String, String> {
    let out = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("failed to run `{program}`: {e}"))?;
    if !out.status.success() && out.stdout.is_empty() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("`{program}` exited {}: {}", out.status, stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Parses `sysctl hw.model machdep.cpu.brand_string hw.memsize ...` output.
pub fn parse_sysctl_output(text: &str) -> SysctlInfo {
    let mut info = SysctlInfo::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        match key {
            "hw.model" => info.hw_model = val.to_string(),
            "machdep.cpu.brand_string" => info.cpu_brand = val.to_string(),
            "hw.memsize" => {
                if let Ok(n) = val.parse::<u64>() {
                    info.memsize_bytes = n;
                }
            }
            "hw.perflevel0.physicalcpu" => {
                info.perf_cpu_cores = val.parse::<u32>().ok();
            }
            "hw.perflevel1.physicalcpu" => {
                info.eff_cpu_cores = val.parse::<u32>().ok();
            }
            "hw.ncpu" => {
                info.logical_cpus = val.parse::<u32>().ok();
            }
            "vm.loadavg" => {
                // Format: `{ 2.41 2.18 1.97 }`
                let cleaned = val.trim_matches(|c| c == '{' || c == '}' || c == ' ');
                let nums: Vec<f64> = cleaned
                    .split_whitespace()
                    .filter_map(|t| t.parse::<f64>().ok())
                    .collect();
                if nums.len() >= 3 {
                    info.load_avg = Some((nums[0], nums[1], nums[2]));
                }
            }
            _ => {}
        }
    }
    info
}

/// Parses `ioreg -r -d 1 -w 0 -c IOAccelerator` output for GPU core count, model name,
/// and `PerformanceStatistics` utilization / memory fields.
pub fn parse_ioreg_ioaccelerator(text: &str) -> IoAcceleratorStats {
    let mut stats = IoAcceleratorStats::default();

    for raw_line in text.lines() {
        let line = raw_line.trim();

        if let Some(rest) = line.strip_prefix("\"gpu-core-count\" = ") {
            stats.gpu_core_count = rest.trim().parse::<u32>().ok();
        } else if let Some(rest) = line.strip_prefix("\"model\" = ") {
            let unquoted = rest.trim().trim_matches('"');
            if !unquoted.is_empty() {
                stats.model = Some(unquoted.to_string());
            }
        } else if line.contains("\"PerformanceStatistics\"") {
            if let Some(v) = extract_ioreg_int(line, "\"Device Utilization %\"=") {
                stats.device_utilization_pct = Some(v as u32);
            }
            if let Some(v) = extract_ioreg_int(line, "\"Renderer Utilization %\"=") {
                stats.renderer_utilization_pct = Some(v as u32);
            }
            if let Some(v) = extract_ioreg_int(line, "\"Tiler Utilization %\"=") {
                stats.tiler_utilization_pct = Some(v as u32);
            }
            if let Some(v) = extract_ioreg_int(line, "\"In use system memory\"=") {
                stats.in_use_system_memory_bytes = Some(v);
            }
            if let Some(v) = extract_ioreg_int(line, "\"Alloc system memory\"=") {
                stats.alloc_system_memory_bytes = Some(v);
            }
        }
    }

    stats
}

fn extract_ioreg_int(line: &str, needle: &str) -> Option<u64> {
    let pos = line.find(needle)?;
    let tail = &line[pos + needle.len()..];
    let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

/// Parses macOS `vm_stat` output (including page size header and page counters).
pub fn parse_vm_stat(text: &str) -> VmStatInfo {
    let mut info = VmStatInfo {
        page_size_bytes: 16384, // arm64 macOS default
        ..Default::default()
    };

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.contains("page size of ") {
            if let Some(pos) = line.find("page size of ") {
                let tail = &line[pos + "page size of ".len()..];
                let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(ps) = digits.parse::<u64>()
                    && ps > 0
                {
                    info.page_size_bytes = ps;
                }
            }
            continue;
        }
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        let count_str = val.trim().trim_end_matches('.');
        let Ok(count) = count_str.parse::<u64>() else {
            continue;
        };
        match key.trim() {
            "Pages free" => info.pages_free = count,
            "Pages active" => info.pages_active = count,
            "Pages inactive" => info.pages_inactive = count,
            "Pages speculative" => info.pages_speculative = count,
            "Pages wired down" => info.pages_wired = count,
            "Pages occupied by compressor" => info.pages_compressor = count,
            "Pages purgeable" => info.pages_purgeable = count,
            _ => {}
        }
    }

    info
}

/// Parses `pmset -g therm` output to detect CPU speed limit throttling or thermal warnings.
pub fn parse_pmset_therm(text: &str) -> ThermalStatus {
    let mut status = ThermalStatus::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("Note: No ") {
            continue;
        }
        if let Some((_, rhs)) = line.split_once("CPU_Speed_Limit") {
            let digits: String = rhs
                .chars()
                .skip_while(|c| !c.is_ascii_digit())
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(pct) = digits.parse::<u32>() {
                status.cpu_speed_limit_pct = Some(pct);
                if pct < 100 {
                    status.throttled = true;
                    status.warnings.push(format!("THERMAL(CPU_Speed_Limit={pct}%)"));
                }
            }
        } else if line.contains("Thermal_Warning") || line.contains("Performance_Warning") {
            let lower = line.to_ascii_lowercase();
            if !lower.contains("= 0") && !lower.contains("no ") {
                status.throttled = true;
                status.warnings.push(format!("THERMAL({line})"));
            }
        }
    }
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_m5_pro_sysctl_ioreg_vmstat_and_pmset_fixtures() {
        let sysctl_text = "\
hw.model: Mac17,9
machdep.cpu.brand_string: Apple M5 Pro
hw.memsize: 68719476736
hw.perflevel0.physicalcpu: 6
hw.perflevel1.physicalcpu: 12
hw.ncpu: 18
vm.loadavg: { 1.42 1.88 2.05 }
";
        let sys = parse_sysctl_output(sysctl_text);
        assert_eq!(sys.hw_model, "Mac17,9");
        assert_eq!(sys.cpu_brand, "Apple M5 Pro");
        assert_eq!(sys.memsize_bytes, 68_719_476_736);
        assert_eq!(sys.perf_cpu_cores, Some(6));
        assert_eq!(sys.eff_cpu_cores, Some(12));
        assert_eq!(sys.logical_cpus, Some(18));
        assert_eq!(sys.load_avg, Some((1.42, 1.88, 2.05)));

        let ioreg_text = r#"
+-o AGXAcceleratorG17X <class AGXAcceleratorG17X>
    {
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=2195914752,"Tiler Utilization %"=12,"Renderer Utilization %"=47,"Device Utilization %"=63,"In use system memory"=169246720}
      "model" = "Apple M5 Pro"
      "gpu-core-count" = 20
    }
"#;
        let io = parse_ioreg_ioaccelerator(ioreg_text);
        assert_eq!(io.model.as_deref(), Some("Apple M5 Pro"));
        assert_eq!(io.gpu_core_count, Some(20));
        assert_eq!(io.device_utilization_pct, Some(63));
        assert_eq!(io.renderer_utilization_pct, Some(47));
        assert_eq!(io.tiler_utilization_pct, Some(12));
        assert_eq!(io.in_use_system_memory_bytes, Some(169_246_720));
        assert_eq!(io.alloc_system_memory_bytes, Some(2_195_914_752));

        let vm_text = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   780013.
Pages active:                                1238918.
Pages inactive:                              1867032.
Pages speculative:                             22180.
Pages wired down:                             184377.
Pages occupied by compressor:                  43007.
";
        let vm = parse_vm_stat(vm_text);
        assert_eq!(vm.page_size_bytes, 16384);
        assert_eq!(vm.pages_free, 780_013);
        assert_eq!(vm.pages_wired, 184_377);
        assert_eq!(vm.wired_bytes(), 184_377 * 16384);

        let therm_clean = "\
Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
";
        let tc = parse_pmset_therm(therm_clean);
        assert!(!tc.throttled);
        assert!(tc.warnings.is_empty());

        let therm_hot = "\
CPU_Scheduler_Limit = 100
CPU_Available_CPUs = 18
CPU_Speed_Limit = 72
";
        let th = parse_pmset_therm(therm_hot);
        assert!(th.throttled);
        assert_eq!(th.cpu_speed_limit_pct, Some(72));
        assert_eq!(th.warnings, vec!["THERMAL(CPU_Speed_Limit=72%)"]);
    }

    #[test]
    fn parses_superalloy_doctor_json_fixture() {
        let json = r#"{
            "ready": true,
            "page_size_16k_verified": true,
            "metal_device": {
                "name": "Apple M5 Pro",
                "supports_metal4": true,
                "supports_apple10_nax": true,
                "recommended_max_working_set_bytes": 55620000000,
                "current_allocated_bytes": 1073741824
            }
        }"#;
        let doc = parse_doctor_json(json).expect("doctor json");
        assert!(doc.ready);
        assert!(doc.metal_device.supports_metal4);
        assert!(doc.metal_device.supports_apple10_nax);
        assert_eq!(doc.metal_device.name, "Apple M5 Pro");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_local_apple_silicon_probe_works_on_this_machine() {
        let gpus = sample_local_apple_silicon("localhost", None)
            .expect("live Apple Silicon telemetry probe must succeed on macOS");
        assert_eq!(gpus.len(), 1);
        let gpu = &gpus[0];
        assert!(gpu.memory_total_bytes >= 8 * 1024 * 1024 * 1024);
        assert!(!gpu.name.is_empty());
        assert!(!gpu.hardware_model.is_empty());
        assert!(gpu.gpu_core_count.unwrap_or(0) > 0);
        assert!(gpu.utilization_pct.is_some());
    }
}
