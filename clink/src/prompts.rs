use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde_json::{Value, json};

use crate::models::DecodeDomain;

const ADJECTIVES: &[&str] = &[
    "annealed", "martensitic", "eutectic", "austenitic", "cryogenic", "kinetic", "harmonic",
    "isotropic", "sintered", "barometric", "elliptical", "laminar", "stochastic", "coherent",
    "radiative", "isothermal", "resonant", "refractory", "crystalline", "modular", "asymptotic",
    "quenched", "magnetic", "transient", "inertial", "calibrated", "differential", "deterministic",
];

const NOUNS: &[&str] = &[
    "telemetry", "spectrometer", "crucible", "ingot", "aperture", "collimator", "calorimeter",
    "pyrometer", "chronometer", "diffractometer", "capacitor", "waveguide", "manifold",
    "dilatometer", "resonator", "actuator", "integrator", "oscillator", "furnace", "lattice",
    "microstructure", "magnetometer", "thermocouple", "precipitate", "trajectory", "quadrature",
    "fluxgate", "dendrite",
];

const VERBS: &[&str] = &[
    "records", "stabilizes", "modulates", "tracks", "integrates", "validates", "propagates",
    "attenuates", "synchronizes", "transforms", "evaluates", "measures", "reconstructs",
    "calibrates", "filters", "projects",
];

const LOCATIONS: &[&str] = &[
    "bay-alpha", "foundry-north", "hearth-delta", "kiln-west", "vault-sigma", "pier-omega",
    "cell-kappa", "deck-theta", "spire-zeta", "basin-tau", "channel-rho", "tower-lambda",
];

#[derive(Clone, Debug)]
pub struct ColdPrefillPrompt {
    pub text: String,
    pub needle: String,
}

/// Generates a deterministic, seeded, prefix-cache-busting prompt with a unique leading salt
/// (`run_nonce` ensures zero cross-run GPU or `temper` prefix-cache hits while keeping the
/// prompt body, length, and needle 100% deterministic from `seed` + `salt`).
pub fn build_cold_prefill_prompt(
    seed: u64,
    salt: u64,
    run_nonce: u64,
    block_count: usize,
) -> ColdPrefillPrompt {
    let mut rng = SmallRng::seed_from_u64(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt);
    let bust_token: u64 = rng.r#gen();
    let needle_code: u32 = rng.gen_range(100_000..999_999);
    let needle = format!("CLINK-{needle_code:06}");

    let blocks = block_count.max(1);
    let needle_pos = (blocks * 3) / 5;

    let mut out = String::with_capacity(blocks * 110 + 256);
    out.push_str(&format!(
        "{run_nonce:016x}:{bust_token:016x}:{salt:08x} Foundry telemetry archive begins.\n"
    ));

    for i in 0..blocks {
        if i == needle_pos {
            out.push_str(&format!(
                "CHECKPOINT ENTRY {i:06}: THE CANONICAL CLINK CALIBRATION CODE IS {needle}. Record this exact token.\n"
            ));
        } else {
            let a = ADJECTIVES[rng.gen_range(0..ADJECTIVES.len())];
            let n1 = NOUNS[rng.gen_range(0..NOUNS.len())];
            let v = VERBS[rng.gen_range(0..VERBS.len())];
            let n2 = NOUNS[rng.gen_range(0..NOUNS.len())];
            let loc = LOCATIONS[rng.gen_range(0..LOCATIONS.len())];
            let val: u32 = rng.gen_range(1000..9999);
            let frac: u32 = rng.gen_range(10..99);
            out.push_str(&format!(
                "Log {i:06} ({loc}): {a} {n1} {v} {n2} at {val}.{frac} units.\n"
            ));
        }
    }

    out.push_str(
        "\n\nRecall the CANONICAL CLINK CALIBRATION CODE from the telemetry archive above. Reply with ONLY that code (format CLINK-XXXXXX).",
    );

    ColdPrefillPrompt { text: out, needle }
}

/// Deterministic, cache-busted decode prompts per domain crafted to reliably produce long outputs
/// without premature EOS. `run_nonce` ensures repeated runs against the same `forge`
/// instance never hit prior runs' `temper` prefix cache while keeping prompt structure identical.
pub fn decode_prompt(
    domain: DecodeDomain,
    seed: u64,
    run_nonce: u64,
    variant: usize,
    target_tokens: usize,
) -> String {
    let mut rng = SmallRng::seed_from_u64(
        seed ^ ((domain as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95))
            ^ (variant as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let salt: u64 = rng.r#gen();
    let approx_words = ((target_tokens as f64) * 0.85).round().max(300.0) as usize;

    let body = match domain {
        DecodeDomain::Prose => {
            const TOPICS: &[&str] = &[
                "a winter metallurgy station perched above an arctic fjord where three engineers test a rare nickel-cobalt turbine blade",
                "a maritime clockmaker in 1890s Lisbon forging a temperature-compensated chronometer spring for a voyage around Cape Horn",
                "an archivist restoring charred foundry ledgers and phase diagrams discovered beneath an abandoned railway viaduct",
                "a deep-sea cable repair crew spending fourteen days at sea during an autumn equinox gale",
            ];
            let topic = TOPICS[variant % TOPICS.len()];
            format!(
                "Write a vivid, richly detailed narrative story of at least {approx_words} words about {topic}. \
                 Include dialogue, sensory detail, scene transitions, and a clear three-act arc. Do not summarize or cut short."
            )
        }
        DecodeDomain::Stem => {
            const TOPICS: &[&str] = &[
                "deriving the continuous-time Kalman-Bucy filter from Bayesian state estimation, including Riccati equation stability and numerical discretization via Runge-Kutta",
                "explaining paged KV-cache memory management, Metal 4 SIMDgroup tensor tiling in unified memory, and roofline analysis between prefill compute-bound and decode memory-bandwidth-bound regimes",
                "deriving precipitation hardening kinetics in nickel-base superalloys using Cahn-Hilliard phase-field equations, Ostwald ripening, and dislocation climb mechanics",
                "analyzing phase transitions in the 2D Ising model using Onsager's solution, transfer matrices, correlation lengths, and Monte Carlo Wolff cluster updates",
            ];
            let topic = TOPICS[variant % TOPICS.len()];
            format!(
                "Write a rigorous, graduate-level technical monograph of at least {approx_words} words {topic}. \
                 Include step-by-step equations, worked numerical examples, edge cases, and failure modes."
            )
        }
        DecodeDomain::Business => {
            const TOPICS: &[&str] = &[
                "a 5-year capital allocation and unit-economics operating plan for an industrial precision-casting manufacturer scaling from 200 to 5,000 units/year",
                "a post-merger integration playbook for combining two regional cold-chain logistics networks across ERP, fleet routing, SLA contracts, and working capital",
                "a comprehensive enterprise go-to-market, pricing tier architecture, and gross-margin sensitivity analysis for an on-premises Apple Silicon AI cluster appliance",
                "a board-level risk register, supply-chain dual-sourcing strategy, and quarterly KPI scorecard for a semiconductor packaging startup",
            ];
            let topic = TOPICS[variant % TOPICS.len()];
            format!(
                "Draft an executive strategy memo of at least {approx_words} words detailing {topic}. \
                 Include structured sections, quantitative assumptions, sensitivity tables, concrete milestones, and risk mitigations."
            )
        }
        DecodeDomain::Coding => {
            const TOPICS: &[&str] = &[
                "a complete, production-quality Rust implementation of an async lock-free ring buffer, bounded SPSC/MPMC channel, and backpressure scheduler with full unit tests",
                "a complete Rust implementation of an HTTP/1.1 + SSE streaming parser and connection pool with chunked transfer decoding, keep-alive timeouts, and exhaustive tests",
                "a complete Rust implementation of a B+Tree key-value storage engine with write-ahead logging, crash recovery, page splits/merges, and range iterators",
                "a complete Rust implementation of a deterministic discrete-event network simulator supporting priority queues, token-bucket rate limiters, TCP AIMD congestion control, and metrics export",
            ];
            let topic = TOPICS[variant % TOPICS.len()];
            format!(
                "Write {topic}. Output clean, idiomatic, fully implemented Rust code (no TODOs or placeholders) with thorough comments and comprehensive tests, totaling at least {approx_words} words."
            )
        }
    };

    format!("[case:{run_nonce:016x}:{salt:012x}:v{variant}] {body}")
}

/// Standard tool definition for smoke & mixed-traffic tool-calling tests (OpenAI format).
pub fn openai_telemetry_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_foundry_telemetry",
            "description": "Retrieve current furnace temperature and quench pressure for a foundry cell.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site": {
                        "type": "string",
                        "description": "Foundry cell name, e.g. Kiln-Alpha"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "kelvin"]
                    }
                },
                "required": ["site"]
            }
        }
    })
}

/// Equivalent tool definition in Anthropic `/v1/messages` schema.
pub fn anthropic_telemetry_tool() -> Value {
    json!({
        "name": "get_foundry_telemetry",
        "description": "Retrieve current furnace temperature and quench pressure for a foundry cell.",
        "input_schema": {
            "type": "object",
            "properties": {
                "site": {
                    "type": "string",
                    "description": "Foundry cell name, e.g. Kiln-Alpha"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "kelvin"]
                }
            },
            "required": ["site"]
        }
    })
}

/// Strict JSON Schema for structured-output smoke test.
pub fn smoke_json_schema() -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "alloy_record",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "alloy": { "type": "string" },
                    "base_element": { "type": "string" },
                    "melting_point_c": { "type": "number" }
                },
                "required": ["alloy", "base_element", "melting_point_c"],
                "additionalProperties": false
            }
        }
    })
}

/// Returns a cache-busted `(system, user)` prompt pair for the unbounded Tetris one-shot benchmark.
pub fn tetris_prompts(run_nonce: u64) -> (String, String) {
    let system = format!(
        "[run:{run_nonce:016x}] You are a master creative coder and game engineer. \
         Produce complete, polished, self-contained HTML5 applications with zero placeholders or truncation."
    );
    let user = "Recreate Tetris as a complete, self-contained single-file HTML5 game (`<!DOCTYPE html>`) \
         with stunning visuals (molten superalloy & neon aesthetics, smooth piece motion, line-clear particle bursts, \
         ghost piece preview, hold queue, next-piece queue, combo & level popups, and subtle screen shake) \
         and synthesized Web Audio API music and sound effects (a catchy classic Korobeiniki-inspired chiptune loop \
         plus rotate, move, hard-drop, line-clear, and game-over SFX with a mute toggle). \
         Include responsive keyboard controls (arrows, space hard drop, C/Shift hold, P pause, M mute) and score/level/lines HUD. \
         Output the entire working HTML file with no placeholders or omissions."
        .to_string();
    (system, user)
}

/// Returns a tiny valid 1x1 solid-red PNG encoded as a data URI for optional vision smoke tests.
pub fn tiny_red_png_data_uri() -> String {
    const PNG_B64: &str =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    format!("data:image/png;base64,{PNG_B64}")
}
