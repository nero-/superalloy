use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};

#[derive(Parser, Debug, Clone)]
#[command(
    name = "clink",
    version,
    about = "CLINK — superalloy Materials-Science Benchmark & Apple Silicon Hardware Telemetry Observatory"
)]
pub struct Cli {
    /// Target `forge` server URL(s) (e.g. --url http://127.0.0.1:8000). Repeatable; auto-discovered if omitted.
    #[arg(long, global = true)]
    pub url: Vec<String>,

    /// API key for authenticated `forge` endpoints (pass via CLI flag or config file).
    #[arg(long, global = true)]
    pub api_key: Option<String>,

    /// Explicit model ID override. Auto-detected from /v1/models if omitted.
    #[arg(long, global = true)]
    pub model: Option<String>,

    /// Path to `superalloy` CLI binary for optional `superalloy doctor --json` telemetry enrichment.
    #[arg(long, global = true)]
    pub superalloy_bin: Option<PathBuf>,

    /// Optional `lattice` multi-Mac cluster config path (defaults to ~/.config/superalloy/lattice.toml).
    #[arg(long, global = true)]
    pub lattice_config: Option<PathBuf>,

    /// Optional Clink config directory (defaults to ~/.config/clink).
    #[arg(long, global = true)]
    pub config_dir: Option<PathBuf>,

    /// Optional `lattice` cluster name when multiple clusters are defined.
    #[arg(long, global = true)]
    pub cluster: Option<String>,

    /// Optional `lattice` group/topology name to bind telemetry and endpoint selection to.
    #[arg(long, global = true)]
    pub group: Option<String>,

    /// Explicit SSH destination (e.g. `user@studio-1` or `~/.ssh/config` alias) for remote macOS telemetry.
    #[arg(long, global = true)]
    pub ssh_host: Option<String>,

    /// Optional SSH username applied when auto-probing remote macOS `forge` hosts.
    #[arg(long, global = true)]
    pub ssh_user: Option<String>,

    /// Disable automatic remote SSH macOS (`sysctl`/`ioreg`) telemetry probing.
    #[arg(long, default_value_t = false, global = true)]
    pub no_ssh_telemetry: bool,

    /// Deterministic PRNG seed controlling prompt generation, random prefill lengths, and mixed traces.
    #[arg(long, default_value_t = 42, global = true)]
    pub seed: u64,

    /// Run profile preset (quick, c1, standard, full).
    #[arg(long, value_enum, default_value_t = Profile::Standard, global = true)]
    pub profile: Profile,

    /// Maximum concurrency bound for decode sweeps and mixed traffic.
    #[arg(long, default_value_t = 8, global = true)]
    pub max_concurrency: usize,

    /// Explicit comma-separated concurrency levels (e.g. --concurrencies 1,2,4,8). Default: 1,2,4 on local Mac.
    #[arg(long = "concurrencies", alias = "concurrency", value_delimiter = ',', global = true)]
    pub concurrencies: Option<Vec<usize>>,

    /// Maximum cold-prefill context length in tokens (clamped to server max_model_len).
    #[arg(long, default_value_t = 131_072, global = true)]
    pub max_prefill: usize,

    /// Target decode output tokens for C>1 batched runs (overrides profile when set).
    #[arg(long, global = true)]
    pub decode_tokens: Option<usize>,

    /// Target decode output tokens specifically for C1 runs.
    #[arg(long, global = true)]
    pub c1_decode_tokens: Option<usize>,

    /// Sampling temperature override for decode benchmarks.
    /// Omit to use the server's model-card reference temperature.
    #[arg(long, global = true)]
    pub decode_temperature: Option<f64>,

    /// Disable model thinking/reasoning during decode benchmarks (`enable_thinking=false` / `reasoning_effort=none`).
    #[arg(long, default_value_t = false, global = true)]
    pub no_thinking: bool,

    /// Reasoning token cap passed as `thinking_token_budget` during decode tests.
    /// Omit to auto-cap thinking models at 64 tokens; pass `0` for uncapped.
    #[arg(long, global = true)]
    pub thinking_budget: Option<u32>,

    /// How aggregate decode tok/s is windowed: `overlap` ([max TTFT .. earliest finish])
    /// or `sustained` (full batch decode span [median TTFT .. last token]).
    #[arg(long, value_enum, default_value_t = AggMode::Overlap, global = true)]
    pub agg_mode: AggMode,

    /// Optional JSON output path to save run results.
    #[arg(short = 'o', long = "json", global = true)]
    pub json_out: Option<PathBuf>,

    /// Optional Markdown / Discord summary card output path to write after a run.
    #[arg(long = "markdown", global = true)]
    pub markdown_out: Option<PathBuf>,

    /// Save generated mixed-traffic session trace to a JSONL file for later 1:1 replay.
    #[arg(long, global = true)]
    pub save_trace: Option<PathBuf>,

    /// Replay a previously saved mixed-traffic JSONL trace file.
    #[arg(long, global = true)]
    pub replay_trace: Option<PathBuf>,

    /// Override measured run count for opt-in eval profiles (`hotel`, `estonia`, `estonia-long`, `lavd`, `needle`, `math`, `code`).
    #[arg(long, global = true)]
    pub eval_runs: Option<usize>,

    /// Override concurrency for opt-in eval profiles.
    #[arg(long, global = true)]
    pub eval_concurrency: Option<usize>,

    /// Override max_tokens for opt-in eval profiles (0 = unbounded).
    #[arg(long, global = true)]
    pub eval_max_tokens: Option<usize>,

    /// Scenarios run in parallel for `--suites tool-eval` (default: 4).
    #[arg(long, default_value_t = 4, global = true)]
    pub tool_eval_parallel: usize,

    /// Include hard-mode multi-turn/nested schema scenarios in `--suites tool-eval`.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, global = true)]
    pub tool_eval_hardmode: bool,

    /// Maximum turns per scenario for `--suites tool-eval`.
    #[arg(long, default_value_t = 8, global = true)]
    pub tool_eval_max_turns: usize,

    /// Per-request timeout in seconds for `--suites tool-eval`.
    #[arg(long, default_value_t = 300, global = true)]
    pub tool_eval_timeout: u64,

    /// Sampling temperature passed to tool-eval scenarios.
    #[arg(long, default_value_t = 0.0, global = true)]
    pub tool_eval_temperature: f64,

    /// Optional path to an external `tool-eval` executable binary (replaces built-in Rust schema validator when provided).
    #[arg(long, global = true)]
    pub tool_eval_bin: Option<PathBuf>,

    /// Extra arguments passed through to `--tool-eval-bin`.
    #[arg(long, global = true)]
    pub tool_eval_args: Option<String>,

    /// Optional local JSONL file or directory for SPEED-Bench prompts (uses built-in pure-Rust corpus when omitted).
    #[arg(long, global = true)]
    pub speed_bench_data: Option<PathBuf>,

    /// Stratified prompts per domain for `--suites speed-bench` (0 = all available).
    #[arg(long, global = true)]
    pub speed_bench_per_category: Option<usize>,

    /// Comma-separated domains for `--suites speed-bench`.
    #[arg(long, value_delimiter = ',', global = true)]
    pub speed_bench_categories: Option<Vec<String>>,

    /// Comma-separated ISL buckets for `--suites speed-bench-throughput`.
    #[arg(long, value_delimiter = ',', global = true)]
    pub speed_bench_isls: Option<Vec<String>>,

    /// Comma-separated entropy tiers (`low_entropy,mixed,high_entropy`).
    #[arg(long, value_delimiter = ',', global = true)]
    pub speed_bench_entropies: Option<Vec<String>>,

    /// Override concurrency for SPEED-Bench qualitative track.
    #[arg(long, global = true)]
    pub speed_bench_concurrency: Option<usize>,

    /// Max output tokens per turn for SPEED-Bench.
    #[arg(long, global = true)]
    pub speed_bench_max_tokens: Option<usize>,

    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand, Debug, Clone)]
pub enum Command {
    /// Launch the interactive Ratatui TUI (default when no subcommand is given).
    Tui {
        /// Optional baseline JSON report to load alongside live runs for instant comparison.
        #[arg(long)]
        baseline: Option<PathBuf>,
    },

    /// Run benchmark suites headlessly (CI / scripting friendly) and optionally write JSON / Markdown.
    Run {
        /// Suites to run (comma-separated or repeated): all, smoke, prefill, decode, mixed, speed-bench, evals, tool-eval, ...
        #[arg(long, value_enum, value_delimiter = ',', default_values_t = vec![SuiteKind::All])]
        suites: Vec<SuiteKind>,
    },

    /// Discover all reachable `forge` instances (local `superalloy run`, mDNS, `lattice`, SSH) and Apple Silicon hardware.
    Discover {
        /// Output discovery results as JSON.
        #[arg(long)]
        as_json: bool,
    },

    /// Inspect host background GPU/CPU load, unified memory pressure, and thermal throttling (`pmset -g therm` / `ioreg`).
    Hygiene {
        /// Output host hygiene report as JSON.
        #[arg(long)]
        as_json: bool,
    },

    /// Compare two or more saved Clink JSON reports side-by-side (e.g. baseline.json mtp.json dflash2.json).
    Compare {
        /// Two or more Clink JSON report paths (first is baseline; each subsequent file is compared against baseline).
        #[arg(required = true, num_args = 2..)]
        reports: Vec<PathBuf>,
        /// Output diff as JSON instead of formatted table.
        #[arg(long)]
        as_json: bool,
    },

    /// Generate a deterministic mixed-traffic JSONL trace file without executing it.
    GenerateTrace {
        /// Output JSONL trace path.
        path: PathBuf,
        /// Number of virtual concurrent users.
        #[arg(long, default_value_t = 8)]
        users: usize,
        /// Turns per virtual user session.
        #[arg(long, default_value_t = 4)]
        turns: usize,
    },

    /// Format a saved Clink JSON report as a Discord / Markdown summary card (and optionally copy to clipboard).
    #[command(alias = "markdown")]
    Discord {
        /// Path to saved Clink JSON report.
        report: PathBuf,
        /// Copy the formatted summary directly to the system clipboard (`pbcopy` / OSC-52).
        #[arg(long, default_value_t = false)]
        copy: bool,
    },
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    /// Fast developer sanity loop (smaller prefill ceiling, shorter decode lengths).
    Quick,
    /// Dedicated C1 deep-decode profile (C1 only, longer decode to capture speculative peaks).
    C1,
    /// Balanced Apple Silicon qualification sweep (prefill up to 64K/clamped, C=1,2,4 default).
    Standard,
    /// Complete qualification sweep (prefill up to 128K, extended concurrency sweep).
    Full,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AggMode {
    /// Pure full-C steady-state window [max_ttft, earliest_finish] (excludes prefill ramp-up and straggler tail).
    #[default]
    Overlap,
    /// Full batch decode span [median_ttft, last_token] (includes straggler tail).
    Sustained,
}

impl AggMode {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Overlap => "ovl",
            Self::Sustained => "sus",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::Overlap => Self::Sustained,
            Self::Sustained => Self::Overlap,
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SuiteKind {
    All,
    Smoke,
    Prefill,
    Decode,
    Mixed,
    Tetris,
    /// Quality eval umbrella: runs `hotel`, `needle`, `math`, and `code` deterministic probes.
    Evals,
    /// Compact 100-room RGB cycling lights reasoning consistency test (expected: 48).
    #[value(alias = "hotel-lights", alias = "lights")]
    Hotel,
    /// Long-context (~700K char) Estonia vendor-chain reasoning consistency test.
    #[value(alias = "estonia-v2")]
    Estonia,
    /// Estonia long-context task wrapped with high-reasoning-effort instructions.
    EstoniaLong,
    /// 167-row CSV ticket ledger context-consistency & arithmetic test (expected: 72, 46.0).
    #[value(alias = "lavd-test", alias = "ledger-lavd")]
    Lavd,
    /// 8K-token synthetic dataset hiding ALPHA/BETA/GAMMA submitted via tool call (expected: 3332).
    #[value(alias = "needle", alias = "checksum", alias = "checksum-3332")]
    NeedleChecksum,
    /// Deterministic multi-step arithmetic & symbolic math verification probes.
    Math,
    /// Deterministic code-tracing & algorithmic output verification probes.
    Code,
    /// OpenAI tool-call JSON-schema validation suite (built-in pure Rust or `--tool-eval-bin` hook).
    #[value(alias = "tool-eval-bench")]
    ToolEval,
    /// High-signal C1/C4 decode + prefill + speculative acceptance `alpha` speed bench.
    #[value(alias = "speedbench", alias = "speed-qual")]
    SpeedBench,
    /// Throughput track (ISL × entropy × concurrency sweep).
    #[value(alias = "speed-tp", alias = "speedbench-throughput")]
    SpeedBenchThroughput,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeedBenchOptions {
    pub data_path: Option<PathBuf>,
    pub per_category: Option<usize>,
    pub categories: Vec<String>,
    pub isls: Vec<String>,
    pub entropies: Vec<String>,
    pub qualitative_concurrency: Option<usize>,
    pub max_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalOptions {
    pub runs: Option<usize>,
    pub concurrency: Option<usize>,
    pub max_tokens: Option<usize>,
    pub tool_eval_parallel: usize,
    pub tool_eval_hardmode: bool,
    pub tool_eval_max_turns: usize,
    pub tool_eval_timeout: u64,
    pub tool_eval_temperature: f64,
    pub tool_eval_bin: Option<PathBuf>,
    pub tool_eval_args: Option<String>,
    pub speed_bench: SpeedBenchOptions,
}

impl Default for EvalOptions {
    fn default() -> Self {
        Self {
            runs: None,
            concurrency: None,
            max_tokens: None,
            tool_eval_parallel: 4,
            tool_eval_hardmode: true,
            tool_eval_max_turns: 8,
            tool_eval_timeout: 300,
            tool_eval_temperature: 0.0,
            tool_eval_bin: None,
            tool_eval_args: None,
            speed_bench: SpeedBenchOptions::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunConfig {
    pub seed: u64,
    pub profile: Profile,
    pub max_concurrency: usize,
    pub concurrency_levels: Vec<usize>,
    pub max_prefill_tokens: usize,
    pub decode_tokens: usize,
    #[serde(default)]
    pub c1_decode_tokens: usize,
    #[serde(default)]
    pub decode_temperature: Option<f64>,
    #[serde(default)]
    pub no_thinking: bool,
    #[serde(default)]
    pub thinking_budget: Option<u32>,
    #[serde(default)]
    pub agg_mode: AggMode,
    pub suites: Vec<SuiteKind>,
    pub save_trace: Option<PathBuf>,
    pub replay_trace: Option<PathBuf>,
    pub json_out: Option<PathBuf>,
    #[serde(default)]
    pub markdown_out: Option<PathBuf>,
    #[serde(default)]
    pub eval: EvalOptions,
}

impl RunConfig {
    pub fn from_cli(cli: &Cli, suites: Vec<SuiteKind>) -> Self {
        let max_c = if cli.profile == Profile::C1 && cli.concurrencies.is_none() {
            1
        } else {
            cli.max_concurrency.max(1)
        };
        let concurrency_levels = match &cli.concurrencies {
            Some(custom) if !custom.is_empty() => {
                let mut v: Vec<usize> = custom.iter().copied().filter(|&c| c > 0).collect();
                v.sort_unstable();
                v.dedup();
                if v.is_empty() { vec![1] } else { v }
            }
            _ => default_concurrency_levels(cli.profile, max_c),
        };

        let max_prefill_tokens = match cli.profile {
            Profile::Quick => cli.max_prefill.min(8_192),
            Profile::C1 => cli.max_prefill.min(32_768),
            Profile::Standard => cli.max_prefill.min(65_536),
            Profile::Full => cli.max_prefill,
        };

        let decode_tokens = cli.decode_tokens.unwrap_or(match cli.profile {
            Profile::Quick => 128,
            Profile::C1 => 1024,
            Profile::Standard => 512,
            Profile::Full => 777,
        });

        let c1_decode_tokens = cli.c1_decode_tokens.unwrap_or_else(|| {
            if let Some(explicit) = cli.decode_tokens {
                explicit
            } else {
                match cli.profile {
                    Profile::Quick => 256,
                    Profile::C1 | Profile::Standard | Profile::Full => 1024,
                }
            }
        });

        let expanded_suites = Self::expand_suites(cli.profile, suites);

        Self {
            seed: cli.seed,
            profile: cli.profile,
            max_concurrency: max_c,
            concurrency_levels,
            max_prefill_tokens,
            decode_tokens,
            c1_decode_tokens,
            decode_temperature: cli.decode_temperature,
            no_thinking: cli.no_thinking,
            thinking_budget: cli.thinking_budget,
            agg_mode: cli.agg_mode,
            suites: expanded_suites,
            save_trace: cli.save_trace.clone(),
            replay_trace: cli.replay_trace.clone(),
            json_out: cli.json_out.clone(),
            markdown_out: cli.markdown_out.clone(),
            eval: EvalOptions {
                runs: cli.eval_runs,
                concurrency: cli.eval_concurrency,
                max_tokens: cli.eval_max_tokens,
                tool_eval_parallel: cli.tool_eval_parallel.max(1),
                tool_eval_hardmode: cli.tool_eval_hardmode,
                tool_eval_max_turns: cli.tool_eval_max_turns.max(1),
                tool_eval_timeout: cli.tool_eval_timeout.max(15),
                tool_eval_temperature: cli.tool_eval_temperature,
                tool_eval_bin: cli.tool_eval_bin.clone(),
                tool_eval_args: cli.tool_eval_args.clone(),
                speed_bench: SpeedBenchOptions {
                    data_path: cli.speed_bench_data.clone(),
                    per_category: cli.speed_bench_per_category,
                    categories: cli.speed_bench_categories.clone().unwrap_or_default(),
                    isls: cli.speed_bench_isls.clone().unwrap_or_default(),
                    entropies: cli.speed_bench_entropies.clone().unwrap_or_default(),
                    qualitative_concurrency: cli.speed_bench_concurrency,
                    max_tokens: cli.speed_bench_max_tokens,
                },
            },
        }
    }

    pub fn expand_suites(profile: Profile, suites: Vec<SuiteKind>) -> Vec<SuiteKind> {
        if suites.is_empty() || suites.contains(&SuiteKind::All) {
            let mut out = vec![SuiteKind::Smoke, SuiteKind::Prefill, SuiteKind::Decode];
            if profile != Profile::C1 {
                out.push(SuiteKind::Mixed);
            }
            out
        } else {
            let mut expanded = Vec::new();
            for s in suites {
                if s == SuiteKind::Evals {
                    for sub in [
                        SuiteKind::Hotel,
                        SuiteKind::NeedleChecksum,
                        SuiteKind::Math,
                        SuiteKind::Code,
                    ] {
                        if !expanded.contains(&sub) {
                            expanded.push(sub);
                        }
                    }
                } else if !expanded.contains(&s) {
                    expanded.push(s);
                }
            }
            expanded
        }
    }

    pub fn decode_tokens_for(&self, concurrency: usize) -> usize {
        if concurrency == 1 && self.c1_decode_tokens > 0 {
            self.c1_decode_tokens
        } else {
            self.decode_tokens
        }
    }
}

fn default_concurrency_levels(profile: Profile, max_c: usize) -> Vec<usize> {
    // Local Apple Silicon defaults to 1,2,4 on Quick/Standard (configurable via --concurrencies 1,2,4,8).
    let base: &[usize] = match profile {
        Profile::Quick => &[1, 2, 4],
        Profile::C1 => &[1],
        Profile::Standard => &[1, 2, 4],
        Profile::Full => &[1, 2, 4, 8, 16],
    };
    let mut levels: Vec<usize> = base.iter().copied().filter(|&c| c <= max_c).collect();
    if levels.is_empty() {
        levels.push(1);
    }
    levels.sort_unstable();
    levels.dedup();
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c1_profile_skips_mixed_by_default_but_allows_explicit() {
        let c1_all = RunConfig::expand_suites(Profile::C1, vec![SuiteKind::All]);
        assert!(!c1_all.contains(&SuiteKind::Mixed));
        assert!(c1_all.contains(&SuiteKind::Smoke));
        assert!(c1_all.contains(&SuiteKind::Prefill));
        assert!(c1_all.contains(&SuiteKind::Decode));

        let c1_explicit = RunConfig::expand_suites(Profile::C1, vec![SuiteKind::Mixed]);
        assert_eq!(c1_explicit, vec![SuiteKind::Mixed]);

        let std_all = RunConfig::expand_suites(Profile::Standard, vec![SuiteKind::All]);
        assert!(std_all.contains(&SuiteKind::Mixed));
    }

    #[test]
    fn default_mac_concurrencies_are_1_2_4_and_overridable() {
        let cli = Cli::try_parse_from(["clink", "run", "--suites", "decode"]).unwrap();
        let cfg = RunConfig::from_cli(&cli, vec![SuiteKind::Decode]);
        assert_eq!(cfg.concurrency_levels, vec![1, 2, 4]);

        let custom = Cli::try_parse_from([
            "clink",
            "--concurrencies",
            "1,2,4,8",
            "run",
            "--suites",
            "decode",
        ])
        .unwrap();
        let cfg_custom = RunConfig::from_cli(&custom, vec![SuiteKind::Decode]);
        assert_eq!(cfg_custom.concurrency_levels, vec![1, 2, 4, 8]);
    }

    #[test]
    fn evals_umbrella_expands_to_quality_probes() {
        let suites = RunConfig::expand_suites(Profile::Standard, vec![SuiteKind::Evals]);
        assert_eq!(
            suites,
            vec![
                SuiteKind::Hotel,
                SuiteKind::NeedleChecksum,
                SuiteKind::Math,
                SuiteKind::Code
            ]
        );
    }
}
