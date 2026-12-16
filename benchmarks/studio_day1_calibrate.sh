#!/usr/bin/env bash
# Mac Studio M5 Ultra Day-1 15-Minute Calibration Script (superalloy / report.md §5.1)
#
# Runs superalloy's own Metal 4 roofline, quantization, 4o6kv, MoE, hybrid/sidecar,
# and dispatch-shootout microbenchmarks serially on an idle GPU under `caffeinate -i`,
# then synthesizes a calibrated `device_profile.json` matching
# `smelt.preparation.tuning.DeviceProfile`.
#
# Rules enforced:
# - Zero rival-engine benchmarks.
# - Zero environment-variable behavior toggles (all options are explicit CLI flags).
# - Serial idle-GPU execution (no overlapping GPU dispatches).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUPERALLOY_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEFAULT_GRAIN_DIR="$(cd "${SUPERALLOY_ROOT}/.." && pwd)/grain"

DRY_RUN=0
QUICK_MODE=0
SYNTHESIZE_ONLY=0
OUT_DIR=""
GRAIN_DIR="${DEFAULT_GRAIN_DIR}"
SUPERALLOY_BIN=""
SHOOTOUT_BIN=""
PYTHON_BIN=""

usage() {
    cat <<'EOF'
Usage: studio_day1_calibrate.sh [OPTIONS]

Run superalloy's Day-1 Apple Silicon calibration suite serially on an idle GPU
and synthesize a calibrated `device_profile.json` matching
`smelt.preparation.tuning.DeviceProfile`.

Options:
  --out-dir <path>          Output directory for raw JSONs and device_profile.json
  --grain-dir <path>        Path to the sibling `grain` repository
  --superalloy-bin <path>   Path to the `superalloy` CLI binary
  --shootout-bin <path>     Path to the `m0-dispatch-shootout` binary
  --python-bin <path>       Path to Python 3 interpreter for profile synthesis
  --quick                   Use shorter quick-mode sweeps for local smoke testing
  --dry-run                 Verify paths, hardware probe, and syntax without running GPU benchmarks
  --synthesize-only         Synthesize device_profile.json from existing JSONs in --out-dir
  -h, --help                Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --quick)
            QUICK_MODE=1
            shift
            ;;
        --synthesize-only)
            SYNTHESIZE_ONLY=1
            shift
            ;;
        --out-dir)
            if [[ $# -lt 2 ]]; then
                echo "Error: --out-dir requires a path argument" >&2
                exit 2
            fi
            OUT_DIR="$2"
            shift 2
            ;;
        --grain-dir)
            if [[ $# -lt 2 ]]; then
                echo "Error: --grain-dir requires a path argument" >&2
                exit 2
            fi
            GRAIN_DIR="$2"
            shift 2
            ;;
        --superalloy-bin)
            if [[ $# -lt 2 ]]; then
                echo "Error: --superalloy-bin requires a path argument" >&2
                exit 2
            fi
            SUPERALLOY_BIN="$2"
            shift 2
            ;;
        --shootout-bin)
            if [[ $# -lt 2 ]]; then
                echo "Error: --shootout-bin requires a path argument" >&2
                exit 2
            fi
            SHOOTOUT_BIN="$2"
            shift 2
            ;;
        --python-bin)
            if [[ $# -lt 2 ]]; then
                echo "Error: --python-bin requires a path argument" >&2
                exit 2
            fi
            PYTHON_BIN="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Hardware & Binary Discovery (sysctl + explicit paths, zero env-var toggles)
# ---------------------------------------------------------------------------

HW_MODEL="$(sysctl -n hw.model 2>/dev/null || echo "unknown")"
HW_MEMSIZE_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo "0")"
CPU_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")"
MACOS_VERSION="$(sw_vers -productVersion 2>/dev/null || echo "27.2.1")"
MACOS_BUILD="$(sw_vers -buildVersion 2>/dev/null || echo "unknown")"
TIMESTAMP_UTC="$(date -u +"%Y%m%dT%H%M%SZ")"

if [[ -z "${OUT_DIR}" ]]; then
    SAFE_MODEL="$(printf '%s' "${HW_MODEL}" | tr -cs 'A-Za-z0-9._-' '_')"
    OUT_DIR="${SUPERALLOY_ROOT}/benchmarks/results/day1_${SAFE_MODEL}_${TIMESTAMP_UTC}"
fi

if [[ -z "${SUPERALLOY_BIN}" ]]; then
    if [[ -x "${SUPERALLOY_ROOT}/superalloy-cli/target/release/superalloy" ]]; then
        SUPERALLOY_BIN="${SUPERALLOY_ROOT}/superalloy-cli/target/release/superalloy"
    elif command -v superalloy >/dev/null 2>&1; then
        SUPERALLOY_BIN="$(command -v superalloy)"
    else
        SUPERALLOY_BIN="${SUPERALLOY_ROOT}/superalloy-cli/target/release/superalloy"
    fi
fi

if [[ -z "${SHOOTOUT_BIN}" ]]; then
    SHOOTOUT_BIN="${SUPERALLOY_ROOT}/superalloy-cli/target/release/m0-dispatch-shootout"
fi

if [[ -z "${PYTHON_BIN}" ]]; then
    ALLOYS_VENV_PY="$(cd "${SUPERALLOY_ROOT}/.." && pwd)/alloys/.venv/bin/python3"
    if [[ -x "${ALLOYS_VENV_PY}" ]]; then
        PYTHON_BIN="${ALLOYS_VENV_PY}"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi

GRAIN_BUILD_DIR="${GRAIN_DIR}/build"
BIN_M0_BW="${GRAIN_BUILD_DIR}/m0_bandwidth"
BIN_W1_PQA8="${GRAIN_BUILD_DIR}/w1_pqa8_roofline"
BIN_W2_4O6="${GRAIN_BUILD_DIR}/w2_4o6kv_bench"
BIN_W3_MOE="${GRAIN_BUILD_DIR}/w3_moe_roofline"
BIN_W4_HYBRID="${GRAIN_BUILD_DIR}/w4_hybrid_sidecar_bench"

MODE_FLAG="--full"
BW_EXTRA_ARGS=(--full)
SHOOTOUT_ARGS=(--iters 10000 --warmup 50 --ops 1000)
if [[ "${QUICK_MODE}" -eq 1 ]]; then
    MODE_FLAG="--quick"
    BW_EXTRA_ARGS=(--sizes 64,256 --warmup 3 --iters 10)
    SHOOTOUT_ARGS=(--iters 200 --warmup 10 --ops 1000)
fi

HW_MEM_GIB="$("${PYTHON_BIN}" -c "import sys; print(f'{int(sys.argv[1]) / (1024**3):.1f}')" "${HW_MEMSIZE_BYTES}")"

echo "=== superalloy Day-1 Apple Silicon Calibration ==="
echo "  hw.model:       ${HW_MODEL}"
echo "  cpu.brand:      ${CPU_BRAND}"
echo "  hw.memsize:     ${HW_MEMSIZE_BYTES} bytes (${HW_MEM_GIB} GiB)"
echo "  macOS:          ${MACOS_VERSION} (${MACOS_BUILD})"
echo "  mode:           $([[ "${QUICK_MODE}" -eq 1 ]] && echo "quick" || echo "full")"
echo "  out_dir:        ${OUT_DIR}"
echo "  grain_build:    ${GRAIN_BUILD_DIR}"
echo "  superalloy_bin: ${SUPERALLOY_BIN}"
echo "  shootout_bin:   ${SHOOTOUT_BIN}"
echo "  python_bin:     ${PYTHON_BIN}"

# ---------------------------------------------------------------------------
# Profile Synthesizer (DeviceProfile schema)
# ---------------------------------------------------------------------------

SYNTH_SCRIPT='
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
superalloy_root = Path(sys.argv[2])
hw_model = sys.argv[3]
hw_memsize = int(sys.argv[4])
cpu_brand = sys.argv[5]
macos_version = sys.argv[6]
macos_build = sys.argv[7]
timestamp_utc = sys.argv[8]

if str(superalloy_root) not in sys.path:
    sys.path.insert(0, str(superalloy_root))

from smelt.preparation.tuning import (
    DEFAULT_OPS_PER_CB_SPLIT,
    DEFAULT_SUBMISSION_MODE,
    MSL_LANGUAGE_VERSION_4_1,
    DeviceProfile,
    SubmissionPolicy,
)

def load_json_optional(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

doctor = load_json_optional(out_dir / "doctor.json")
m0_bw = load_json_optional(out_dir / "m0_bandwidth.json")
w1_pqa8 = load_json_optional(out_dir / "w1_pqa8_roofline.json")
w2_4o6 = load_json_optional(out_dir / "w2_4o6kv_bench.json")
w3_moe = load_json_optional(out_dir / "w3_moe_roofline.json")
w4_hybrid = load_json_optional(out_dir / "w4_hybrid_sidecar_bench.json")
shootout = load_json_optional(out_dir / "m0_dispatch_shootout.json")

defaults = DeviceProfile()
metal_dev = doctor.get("metal_device") or m0_bw.get("device") or w1_pqa8.get("device") or {}
host_info = doctor.get("host") or {}

device_name = str(metal_dev.get("name") or cpu_brand or defaults.name)
resolved_hw_model = str(host_info.get("hw_model") or hw_model or defaults.hw_model)
resolved_macos = str(host_info.get("macos_product_version") or macos_version or defaults.macos_version)
supports_metal4 = bool(metal_dev.get("supports_metal4", defaults.supports_metal4))
supports_apple10_nax = bool(metal_dev.get("supports_apple10_nax", defaults.supports_apple10_nax))
gpu_family = "apple10" if supports_apple10_nax else "apple9"
rec_ws = int(metal_dev.get("recommended_max_working_set_bytes") or defaults.recommended_working_set_bytes)

# 1. M0.1 UMA bandwidth ceilings (read / copy / write)
bw_read = defaults.bw_read_gbps
bw_copy = defaults.bw_copy_gbps
bw_write = defaults.bw_write_gbps
bw_results = m0_bw.get("results") or []
if bw_results:
    reads = [float(r["median_gbps"]) for r in bw_results if r.get("op") == "read" and "median_gbps" in r]
    copies = [float(r["median_gbps"]) for r in bw_results if r.get("op") == "copy" and "median_gbps" in r]
    writes = [float(r["median_gbps"]) for r in bw_results if r.get("op") == "write" and "median_gbps" in r]
    if reads:
        bw_read = max(reads)
    if copies:
        bw_copy = max(copies)
    if writes:
        bw_write = max(writes)

# 2. W1 PQA8 / linear prefill & QMV decode ceilings
w1_peaks = w1_pqa8.get("summary_peaks") or {}
def pick_pos(mapping: dict, key: str, fallback: float) -> float:
    val = mapping.get(key)
    if val is None:
        return fallback
    f = float(val)
    return f if f > 0.0 else fallback

bf16_tflops = pick_pos(w1_peaks, "bf16_tflops", defaults.bf16_tflops)
int8_tops = pick_pos(w1_peaks, "w8a8_int8_raw_tops", defaults.int8_tops)
w8a8_int8_tops = pick_pos(w1_peaks, "w8a8_int8_net_tops", defaults.w8a8_int8_tops)
mxfp4_a16_tflops = pick_pos(w1_peaks, "mxfp4_a16_inline_net_tflops", defaults.mxfp4_a16_inline_tflops)
bf16_int4_tgd_tflops = pick_pos(w1_peaks, "bf16_int4_tgd_tflops", defaults.bf16_int4_tgd_tflops)
qa8_tgi8_tops = pick_pos(w1_peaks, "qa8_tgi8_net_tops", defaults.qa8_tgi8_tops)
pqa8_longk_tops = pick_pos(w1_peaks, "pqa8_longk_net_tops", defaults.pqa8_longk_tops)
qmv4_qa8_gbps = pick_pos(w1_peaks, "qmv4_qa8_gbps", defaults.qmv4_qa8_gbps)
qmv4_mxfp4_gbps = pick_pos(w1_peaks, "qmv4_mxfp4_gbps", defaults.qmv4_mxfp4_gbps)
qmv8_int8_gbps = pick_pos(w1_peaks, "qmv8_int8_gbps", defaults.qmv8_int8_gbps)
qmv4_pqa8_gbps = pick_pos(w1_peaks, "qmv4_pqa8_gbps", defaults.qmv4_pqa8_gbps)

# 3. W3 MoE + NVFP4 ceilings
w3_peaks = w3_moe.get("summary_peaks") or {}
nvfp4_w4a16_tflops = pick_pos(w3_peaks, "nvfp4_prefill_tflops", defaults.nvfp4_w4a16_tflops)
qmv4_nvfp4_gbps = pick_pos(w3_peaks, "nvfp4_decode_gbps", defaults.qmv4_nvfp4_gbps)

# 4. M0.4 dispatch shootout submission policy
sub_mode = DEFAULT_SUBMISSION_MODE
ops_per_cb_split = DEFAULT_OPS_PER_CB_SPLIT
valid_modes = {"direct_cb_split_250", "direct_cb_split_500", "direct_single_cb", "icb_optimized"}
winner = shootout.get("winner_arm")
if isinstance(winner, str) and winner in valid_modes:
    sub_mode = winner
    for arm in shootout.get("arms") or []:
        if arm.get("name") == winner and "cb_split" in arm:
            ops_per_cb_split = int(arm["cb_split"])
            break

submission = SubmissionPolicy(mode=sub_mode, ops_per_cb_split=ops_per_cb_split)
submission.validate()

profile = DeviceProfile(
    name=device_name,
    hw_model=resolved_hw_model,
    gpu_family=gpu_family,
    macos_version=resolved_macos,
    msl_version=MSL_LANGUAGE_VERSION_4_1,
    supports_metal4=supports_metal4,
    supports_apple10_nax=supports_apple10_nax,
    recommended_working_set_bytes=rec_ws,
    bw_read_gbps=round(bw_read, 3),
    bw_copy_gbps=round(bw_copy, 3),
    bw_write_gbps=round(bw_write, 3),
    bf16_tflops=round(bf16_tflops, 3),
    int8_tops=round(int8_tops, 3),
    w8a8_int8_tops=round(w8a8_int8_tops, 3),
    mxfp4_a16_inline_tflops=round(mxfp4_a16_tflops, 3),
    nvfp4_w4a16_tflops=round(nvfp4_w4a16_tflops, 3),
    bf16_int4_tgd_tflops=round(bf16_int4_tgd_tflops, 3),
    qa8_tgi8_tops=round(qa8_tgi8_tops, 3),
    pqa8_longk_tops=round(pqa8_longk_tops, 3),
    qmv4_qa8_gbps=round(qmv4_qa8_gbps, 3),
    qmv4_mxfp4_gbps=round(qmv4_mxfp4_gbps, 3),
    qmv4_nvfp4_gbps=round(qmv4_nvfp4_gbps, 3),
    qmv8_int8_gbps=round(qmv8_int8_gbps, 3),
    qmv4_pqa8_gbps=round(qmv4_pqa8_gbps, 3),
    m_cross_mxfp4=defaults.m_cross_mxfp4,
    m_cross_nvfp4=defaults.m_cross_nvfp4,
    m_cross_qa8=defaults.m_cross_qa8,
    m_cross_int8=defaults.m_cross_int8,
    m_cross_pqa8=defaults.m_cross_pqa8,
    submission=submission,
)

payload = profile.to_dict()
payload["bw_copy_gbps"] = profile.bw_copy_gbps
payload["bw_write_gbps"] = profile.bw_write_gbps
payload["calibration_meta"] = {
    "timestamp_utc": timestamp_utc,
    "physical_memory_bytes": hw_memsize,
    "macos_build": macos_build,
    "pqa8_kill_switch": w1_pqa8.get("pqa8_kill_switch"),
    "w2_4o6kv_present": bool(w2_4o6),
    "w3_moe_decode_gate": w3_moe.get("gpt_oss_decode_gate"),
    "w4_hybrid_sidecar_present": bool(w4_hybrid),
    "dispatch_shootout_winner": shootout.get("winner_arm"),
}

out_path = out_dir / "device_profile.json"
out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"Wrote calibrated DeviceProfile: {out_path}")
'

# ---------------------------------------------------------------------------
# Dry-Run Path & Syntax Verification (< 1s, zero GPU benchmarks executed)
# ---------------------------------------------------------------------------

check_bin_status() {
    local label="$1"
    local path="$2"
    local required="$3"
    if [[ -x "${path}" ]]; then
        echo "  [OK]       ${label}: ${path}"
    elif [[ "${required}" == "optional" ]]; then
        echo "  [OPTIONAL] ${label}: not built (${path}) — will skip cleanly"
    else
        echo "  [MISSING]  ${label}: ${path}"
    fi
}

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo ""
    echo "=== Dry-Run Verification (no GPU benchmarks executed) ==="
    check_bin_status "superalloy CLI" "${SUPERALLOY_BIN}" "required"
    check_bin_status "m0_bandwidth" "${BIN_M0_BW}" "required"
    check_bin_status "w1_pqa8_roofline" "${BIN_W1_PQA8}" "required"
    check_bin_status "w2_4o6kv_bench" "${BIN_W2_4O6}" "required"
    check_bin_status "w3_moe_roofline" "${BIN_W3_MOE}" "required"
    check_bin_status "w4_hybrid_sidecar_bench" "${BIN_W4_HYBRID}" "optional"
    check_bin_status "m0-dispatch-shootout" "${SHOOTOUT_BIN}" "required"
    if command -v caffeinate >/dev/null 2>&1; then
        echo "  [OK]       caffeinate: $(command -v caffeinate)"
    else
        echo "  [OPTIONAL] caffeinate: not available on this host"
    fi

    # Verify embedded DeviceProfile synthesizer syntax & smelt import cleanly
    "${PYTHON_BIN}" -c "import sys; sys.path.insert(0, sys.argv[1]); compile(sys.argv[2], '<device_profile_synthesizer>', 'exec'); from smelt.preparation.tuning import DeviceProfile; assert DeviceProfile().msl_version == 'MTLLanguageVersion4_1'" "${SUPERALLOY_ROOT}" "${SYNTH_SCRIPT}"
    echo "  [OK]       DeviceProfile synthesizer syntax & smelt.preparation.tuning import verified"

    echo ""
    echo "=== Planned Serial Execution Steps ==="
    echo "  0. ${SUPERALLOY_BIN} doctor --json > ${OUT_DIR}/doctor.json"
    echo "  1. ${BIN_M0_BW} ${BW_EXTRA_ARGS[*]} --json-out ${OUT_DIR}/m0_bandwidth.json"
    echo "  2. ${BIN_W1_PQA8} ${MODE_FLAG} --json-out ${OUT_DIR}/w1_pqa8_roofline.json"
    echo "  3. ${BIN_W2_4O6} ${MODE_FLAG} --json-out ${OUT_DIR}/w2_4o6kv_bench.json"
    echo "  4. ${BIN_W3_MOE} ${MODE_FLAG} --json-out ${OUT_DIR}/w3_moe_roofline.json"
    if [[ -x "${BIN_W4_HYBRID}" ]]; then
        echo "  5. ${BIN_W4_HYBRID} ${MODE_FLAG} --json-out ${OUT_DIR}/w4_hybrid_sidecar_bench.json"
    else
        echo "  5. [skip if not built] ${BIN_W4_HYBRID} ${MODE_FLAG} --json-out ${OUT_DIR}/w4_hybrid_sidecar_bench.json"
    fi
    echo "  6. ${SHOOTOUT_BIN} ${SHOOTOUT_ARGS[*]} --json-out ${OUT_DIR}/m0_dispatch_shootout.json"
    echo "  7. Synthesize ${OUT_DIR}/device_profile.json"
    echo ""
    echo "Dry-run completed cleanly."
    exit 0
fi

mkdir -p "${OUT_DIR}"

if [[ "${SYNTHESIZE_ONLY}" -eq 1 ]]; then
    "${PYTHON_BIN}" -c "${SYNTH_SCRIPT}" \
        "${OUT_DIR}" \
        "${SUPERALLOY_ROOT}" \
        "${HW_MODEL}" \
        "${HW_MEMSIZE_BYTES}" \
        "${CPU_BRAND}" \
        "${MACOS_VERSION}" \
        "${MACOS_BUILD}" \
        "${TIMESTAMP_UTC}"
    exit 0
fi

# ---------------------------------------------------------------------------
# Live Serial Idle-GPU Calibration Under `caffeinate -i`
# ---------------------------------------------------------------------------

for req_bin in "${SUPERALLOY_BIN}" "${BIN_M0_BW}" "${BIN_W1_PQA8}" "${BIN_W2_4O6}" "${BIN_W3_MOE}" "${SHOOTOUT_BIN}"; do
    if [[ ! -x "${req_bin}" ]]; then
        echo "Error: required calibration binary is missing or not executable: ${req_bin}" >&2
        exit 1
    fi
done

CAFFEINATE_PID=""
cleanup() {
    if [[ -n "${CAFFEINATE_PID}" ]]; then
        kill "${CAFFEINATE_PID}" 2>/dev/null || true
        wait "${CAFFEINATE_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if command -v caffeinate >/dev/null 2>&1; then
    caffeinate -i -w "$$" &
    CAFFEINATE_PID="$!"
    echo "Held idle-sleep assertion via caffeinate -i (pid=${CAFFEINATE_PID})"
fi

echo ""
echo "[0/6] Running superalloy doctor --json..."
"${SUPERALLOY_BIN}" doctor --json > "${OUT_DIR}/doctor.json"

echo "[1/6] Running m0_bandwidth (${BW_EXTRA_ARGS[*]})..."
"${BIN_M0_BW}" "${BW_EXTRA_ARGS[@]}" --json-out "${OUT_DIR}/m0_bandwidth.json"

echo "[2/6] Running w1_pqa8_roofline (${MODE_FLAG})..."
"${BIN_W1_PQA8}" "${MODE_FLAG}" --json-out "${OUT_DIR}/w1_pqa8_roofline.json" > /dev/null

echo "[3/6] Running w2_4o6kv_bench (${MODE_FLAG})..."
"${BIN_W2_4O6}" "${MODE_FLAG}" --json-out "${OUT_DIR}/w2_4o6kv_bench.json" > /dev/null

echo "[4/6] Running w3_moe_roofline (${MODE_FLAG})..."
"${BIN_W3_MOE}" "${MODE_FLAG}" --json-out "${OUT_DIR}/w3_moe_roofline.json" > /dev/null

if [[ -x "${BIN_W4_HYBRID}" ]]; then
    echo "[5/6] Running w4_hybrid_sidecar_bench (${MODE_FLAG})..."
    "${BIN_W4_HYBRID}" "${MODE_FLAG}" --json-out "${OUT_DIR}/w4_hybrid_sidecar_bench.json" > /dev/null
else
    echo "[5/6] Skipping w4_hybrid_sidecar_bench (not built at ${BIN_W4_HYBRID})"
fi

echo "[6/6] Running quench m0-dispatch-shootout (${SHOOTOUT_ARGS[*]})..."
"${SHOOTOUT_BIN}" "${SHOOTOUT_ARGS[@]}" --json-out "${OUT_DIR}/m0_dispatch_shootout.json"

echo ""
echo "Synthesizing calibrated DeviceProfile..."
"${PYTHON_BIN}" -c "${SYNTH_SCRIPT}" \
    "${OUT_DIR}" \
    "${SUPERALLOY_ROOT}" \
    "${HW_MODEL}" \
    "${HW_MEMSIZE_BYTES}" \
    "${CPU_BRAND}" \
    "${MACOS_VERSION}" \
    "${MACOS_BUILD}" \
    "${TIMESTAMP_UTC}"

echo "Day-1 calibration finished cleanly: ${OUT_DIR}/device_profile.json"
