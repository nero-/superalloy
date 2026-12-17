//! Side-by-side comparison of two or more `assay` JSON receipts (e.g. `baseline.json` vs
//! `mtp.json` vs `dflash2.json`), reporting exact `tok/s` speedup, speculative `alpha`,
//! TTFT/ITL deltas, and quality pass deltas with parity & thermal throttle warnings.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::models::AssayReport;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetricDiff {
    pub group: String,
    pub label: String,
    pub unit: String,
    pub higher_is_better: bool,
    pub baseline: f64,
    pub candidate: f64,
    pub delta_pct: f64,
    pub speedup_x: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub baseline_label: String,
    pub candidate_label: String,
    pub warnings: Vec<String>,
    pub diffs: Vec<MetricDiff>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MultiComparisonReport {
    pub baseline_label: String,
    pub comparisons: Vec<ComparisonReport>,
}

pub fn load_report(path: &Path) -> Result<AssayReport> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read report {}", path.display()))?;
    let report: AssayReport = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse Assay JSON {}", path.display()))?;
    Ok(report)
}

pub fn compare_many(labeled: &[(String, AssayReport)]) -> Result<MultiComparisonReport> {
    if labeled.len() < 2 {
        bail!("compare requires at least 2 reports (baseline and >= 1 candidate)");
    }
    let (base_label, base_report) = &labeled[0];
    let mut comparisons = Vec::with_capacity(labeled.len() - 1);
    for (cand_label, cand_report) in &labeled[1..] {
        let mut comp = compare_reports(base_report, cand_report);
        comp.baseline_label = base_label.clone();
        comp.candidate_label = cand_label.clone();
        comparisons.push(comp);
    }
    Ok(MultiComparisonReport {
        baseline_label: base_label.clone(),
        comparisons,
    })
}

pub fn compare_reports(base: &AssayReport, cand: &AssayReport) -> ComparisonReport {
    let mut warnings = Vec::new();
    let mut diffs = Vec::new();

    if base.provenance.config.seed != cand.provenance.config.seed {
        warnings.push(format!(
            "Seed mismatch: baseline={} vs candidate={}",
            base.provenance.config.seed, cand.provenance.config.seed
        ));
    }
    if base.provenance.config.profile != cand.provenance.config.profile {
        warnings.push(format!(
            "Profile mismatch: baseline={:?} vs candidate={:?}",
            base.provenance.config.profile, cand.provenance.config.profile
        ));
    }
    let base_model = base.provenance.model.as_ref().map(|m| m.id.as_str());
    let cand_model = cand.provenance.model.as_ref().map(|m| m.id.as_str());
    if base_model != cand_model {
        warnings.push(format!(
            "Model mismatch: baseline={:?} vs candidate={:?}",
            base_model, cand_model
        ));
    }
    if base.telemetry.any_throttled {
        warnings.push(format!(
            "Baseline run experienced thermal throttling: {}",
            base.telemetry.throttle_events.join(", ")
        ));
    }
    if cand.telemetry.any_throttled {
        warnings.push(format!(
            "Candidate run experienced thermal throttling: {}",
            cand.telemetry.throttle_events.join(", ")
        ));
    }
    if base.provenance.cancelled_early || cand.provenance.cancelled_early {
        warnings.push("One or both runs were cancelled early (partial results).".into());
    }

    let push_diff = |diffs: &mut Vec<MetricDiff>,
                     group: &str,
                     label: String,
                     unit: &str,
                     higher_is_better: bool,
                     b: f64,
                     c: f64| {
        if b.is_finite() && c.is_finite() && b.abs() > 1e-9 {
            let delta_pct = ((c - b) / b) * 100.0;
            let speedup_x = if higher_is_better {
                Some(c / b)
            } else if c.abs() > 1e-9 {
                Some(b / c)
            } else {
                None
            };
            diffs.push(MetricDiff {
                group: group.to_string(),
                label,
                unit: unit.to_string(),
                higher_is_better,
                baseline: b,
                candidate: c,
                delta_pct,
                speedup_x,
            });
        }
    };

    // Smoke pass rate delta
    if let (Some(bs), Some(cs)) = (&base.smoke, &cand.smoke) {
        let rate = |checks: &[crate::models::SmokeCheckResult]| {
            let active: Vec<_> = checks.iter().filter(|c| !c.skipped).collect();
            if active.is_empty() {
                None
            } else {
                let p = active.iter().filter(|c| c.passed).count();
                Some((p as f64 / active.len() as f64) * 100.0)
            }
        };
        if let (Some(br), Some(cr)) = (rate(&bs.checks), rate(&cs.checks)) {
            push_diff(&mut diffs, "Smoke", "Pass rate".into(), "%", true, br, cr);
        }
    }

    // Prefill diffs matched by label
    if let (Some(bp), Some(cp)) = (&base.prefill, &cand.prefill) {
        for bpt in &bp.points {
            if let Some(cpt) = cp.points.iter().find(|p| p.label == bpt.label) {
                if let (Some(bv), Some(cv)) = (bpt.prefill_tok_s, cpt.prefill_tok_s) {
                    push_diff(
                        &mut diffs,
                        "Prefill",
                        format!("{} prefill", bpt.label),
                        "tok/s",
                        true,
                        bv,
                        cv,
                    );
                }
                if let (Some(bv), Some(cv)) = (bpt.ttft_ms, cpt.ttft_ms) {
                    push_diff(
                        &mut diffs,
                        "Prefill",
                        format!("{} TTFT", bpt.label),
                        "ms",
                        false,
                        bv,
                        cv,
                    );
                }
            }
        }
        if let (Some(br), Some(cr)) = (&bp.retention, &cp.retention) {
            if let (Some(bv), Some(cv)) = (br.retention_32k_vs_8k_pct, cr.retention_32k_vs_8k_pct) {
                push_diff(
                    &mut diffs,
                    "Retain",
                    "32K vs 8K".into(),
                    "%",
                    true,
                    bv,
                    cv,
                );
            }
            if let (Some(bv), Some(cv)) = (br.retention_128k_vs_8k_pct, cr.retention_128k_vs_8k_pct)
            {
                push_diff(
                    &mut diffs,
                    "Retain",
                    "128K vs 8K".into(),
                    "%",
                    true,
                    bv,
                    cv,
                );
            }
        }
    }

    // Decode diffs matched by (domain, concurrency)
    if let (Some(bd), Some(cd)) = (&base.decode, &cand.decode) {
        for bc in &bd.cells {
            if let Some(cc) = cd
                .cells
                .iter()
                .find(|c| c.domain == bc.domain && c.concurrency == bc.concurrency)
            {
                let tag = format!("{} C{}", bc.domain.label(), bc.concurrency);
                push_diff(
                    &mut diffs,
                    "Decode",
                    format!("{tag} agg"),
                    "tok/s",
                    true,
                    bc.aggregate_tok_s,
                    cc.aggregate_tok_s,
                );
                if let (Some(ba), Some(ca)) = (bc.speculative_alpha, cc.speculative_alpha) {
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} alpha"),
                        "tok/st",
                        true,
                        ba,
                        ca,
                    );
                }
                if let (Some(bs), Some(cs)) = (bc.verify_steps_per_sec, cc.verify_steps_per_sec) {
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} steps"),
                        "st/s",
                        true,
                        bs,
                        cs,
                    );
                }
                if bc.ttft_ms.count > 0 && cc.ttft_ms.count > 0 {
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} TTFT p50"),
                        "ms",
                        false,
                        bc.ttft_ms.p50,
                        cc.ttft_ms.p50,
                    );
                }
                if bc.itl_ms.count > 0 && cc.itl_ms.count > 0 {
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} ITL p50"),
                        "ms",
                        false,
                        bc.itl_ms.p50,
                        cc.itl_ms.p50,
                    );
                    push_diff(
                        &mut diffs,
                        "Decode",
                        format!("{tag} ITL p95"),
                        "ms",
                        false,
                        bc.itl_ms.p95,
                        cc.itl_ms.p95,
                    );
                }
            }
        }
    }

    // Mixed traffic diffs
    if let (Some(bm), Some(cm)) = (&base.mixed, &cand.mixed) {
        if bm.trace_sha256 != cm.trace_sha256 {
            warnings.push(format!(
                "Mixed trace SHA mismatch: baseline={} vs candidate={}",
                &bm.trace_sha256[..bm.trace_sha256.len().min(12)],
                &cm.trace_sha256[..cm.trace_sha256.len().min(12)]
            ));
        }
        push_diff(
            &mut diffs,
            "Mixed",
            "Aggregate".into(),
            "tok/s",
            true,
            bm.aggregate_tok_s,
            cm.aggregate_tok_s,
        );
        if let (Some(ba), Some(ca)) = (bm.speculative_alpha, cm.speculative_alpha) {
            push_diff(&mut diffs, "Mixed", "alpha".into(), "tok/st", true, ba, ca);
        }
        if bm.itl_ms.count > 0 && cm.itl_ms.count > 0 {
            push_diff(
                &mut diffs,
                "Mixed",
                "ITL p95".into(),
                "ms",
                false,
                bm.itl_ms.p95,
                cm.itl_ms.p95,
            );
        }
    }

    // Quality eval diffs matched by profile_id
    for be in &base.evals {
        if let Some(ce) = cand.evals.iter().find(|e| e.profile_id == be.profile_id) {
            push_diff(
                &mut diffs,
                "Eval",
                format!("{} pass%", be.profile_id),
                "%",
                true,
                be.pass_rate_pct,
                ce.pass_rate_pct,
            );
            if let (Some(ba), Some(ca)) = (be.speculative_alpha, ce.speculative_alpha) {
                push_diff(
                    &mut diffs,
                    "Eval",
                    format!("{} alpha", be.profile_id),
                    "tok/st",
                    true,
                    ba,
                    ca,
                );
            }
        }
    }

    // Tool-eval diff
    if let (Some(bt), Some(ct)) = (&base.tool_eval, &cand.tool_eval)
        && let (Some(bs), Some(cs)) = (bt.final_score, ct.final_score)
    {
        push_diff(
            &mut diffs,
            "ToolEval",
            "Schema score".into(),
            "%",
            true,
            bs,
            cs,
        );
    }

    // Speed-bench diffs
    if let (Some(bsb), Some(csb)) = (&base.speed_bench, &cand.speed_bench) {
        if let (Some(bv), Some(cv)) = (bsb.c1_decode_tok_s, csb.c1_decode_tok_s) {
            push_diff(
                &mut diffs,
                "SpeedB",
                "C1 decode".into(),
                "tok/s",
                true,
                bv,
                cv,
            );
        }
        if let (Some(bv), Some(cv)) = (bsb.c4_decode_tok_s, csb.c4_decode_tok_s) {
            push_diff(
                &mut diffs,
                "SpeedB",
                "C4 decode".into(),
                "tok/s",
                true,
                bv,
                cv,
            );
        }
        if let (Some(ba), Some(ca)) = (bsb.macro_acceptance_len, csb.macro_acceptance_len) {
            push_diff(
                &mut diffs,
                "SpeedB",
                "Macro alpha".into(),
                "tok/st",
                true,
                ba,
                ca,
            );
        }
    }

    ComparisonReport {
        baseline_label: "baseline".into(),
        candidate_label: "candidate".into(),
        warnings,
        diffs,
    }
}

pub fn format_comparison_table(comp: &ComparisonReport) -> String {
    let mut out = String::new();
    if !comp.warnings.is_empty() {
        out.push_str("WARNINGS:\n");
        for w in &comp.warnings {
            out.push_str(&format!("  ! {w}\n"));
        }
        out.push('\n');
    }
    out.push_str(&format!(
        "{:<8}  {:<24}  {:>12}  {:>12}  {:>9}  {:>7}  {}\n",
        "SUITE", "METRIC", "BASELINE", "CANDIDATE", "DELTA", "SPEEDUP", "STATUS"
    ));
    out.push_str(&"-".repeat(90));
    out.push('\n');

    for d in &comp.diffs {
        let improved = if d.higher_is_better {
            d.delta_pct > 2.0
        } else {
            d.delta_pct < -2.0
        };
        let regressed = if d.higher_is_better {
            d.delta_pct < -2.0
        } else {
            d.delta_pct > 2.0
        };
        let status = if improved {
            "BETTER"
        } else if regressed {
            "REGRESSED"
        } else {
            "~FLAT"
        };
        let sp = d
            .speedup_x
            .map(|x| format!("{x:.2}x"))
            .unwrap_or_else(|| "--".into());
        out.push_str(&format!(
            "{:<8}  {:<24}  {:>7.2} {:<4} {:>7.2} {:<4} {:>+8.1}%  {:>7}  {}\n",
            d.group,
            d.label,
            d.baseline,
            d.unit,
            d.candidate,
            d.unit,
            d.delta_pct,
            sp,
            status
        ));
    }
    out
}

pub fn format_multi_comparison_table(multi: &MultiComparisonReport) -> String {
    if multi.comparisons.len() == 1 {
        let c = &multi.comparisons[0];
        let mut out = format!(
            "ASSAY COMPARE: {} (baseline) vs {}\n\n",
            c.baseline_label, c.candidate_label
        );
        out.push_str(&format_comparison_table(c));
        return out;
    }

    let mut out = format!(
        "ASSAY MULTI-RECEIPT COMPARE (baseline: {})\n",
        multi.baseline_label
    );
    out.push_str(&"=".repeat(90));
    out.push('\n');
    for c in &multi.comparisons {
        out.push_str(&format!(
            "\n>>> {} vs {} <<<\n",
            c.baseline_label, c.candidate_label
        ));
        out.push_str(&format_comparison_table(c));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{AggMode, Profile, RunConfig};
    use crate::models::{
        CORPUS_VERSION, ClusterTopology, DecodeCellResult, DecodeDomain, DecodeSuiteResult,
        EvalProfileResult, ModelInfo, Provenance, REPORT_SCHEMA_VERSION, SummaryStats, TOOL_NAME,
        TelemetrySummary,
    };
    use chrono::Utc;

    fn make_receipt(model: &str, c1_tok_s: f64, alpha: f64, itl_p95: f64, math_pass: f64) -> AssayReport {
        AssayReport {
            tool: TOOL_NAME.into(),
            provenance: Provenance {
                tool: TOOL_NAME.into(),
                schema_version: REPORT_SCHEMA_VERSION,
                assay_version: "0.1.0".into(),
                corpus_version: CORPUS_VERSION.into(),
                run_nonce: 1,
                started_at: Utc::now(),
                finished_at: Some(Utc::now()),
                client_hostname: "m5pro".into(),
                target_url: "http://127.0.0.1:8000".into(),
                discovery_sources: vec![],
                mdns_run_id: None,
                model: Some(ModelInfo {
                    id: model.into(),
                    ..Default::default()
                }),
                topology: ClusterTopology::default(),
                config: RunConfig {
                    seed: 42,
                    profile: Profile::Standard,
                    max_concurrency: 4,
                    concurrency_levels: vec![1, 2, 4],
                    max_prefill_tokens: 65_536,
                    decode_tokens: 512,
                    c1_decode_tokens: 1024,
                    decode_temperature: None,
                    no_thinking: false,
                    thinking_budget: None,
                    agg_mode: AggMode::Overlap,
                    suites: vec![],
                    save_trace: None,
                    replay_trace: None,
                    json_out: None,
                    markdown_out: None,
                    eval: Default::default(),
                },
                cancelled_early: false,
            },
            warmup_ms: Some(100.0),
            host_hygiene: None,
            smoke: None,
            prefill: None,
            decode: Some(DecodeSuiteResult {
                cells: vec![DecodeCellResult {
                    domain: DecodeDomain::Coding,
                    concurrency: 1,
                    aggregate_tok_s: c1_tok_s,
                    speculative_alpha: Some(alpha),
                    itl_ms: SummaryStats {
                        count: 100,
                        p50: itl_p95 * 0.8,
                        p95: itl_p95,
                        ..Default::default()
                    },
                    ..Default::default()
                }],
            }),
            mixed: None,
            tetris: None,
            evals: vec![EvalProfileResult {
                profile_id: "math".into(),
                pass_rate_pct: math_pass,
                ..Default::default()
            }],
            tool_eval: None,
            speed_bench: None,
            telemetry: TelemetrySummary::default(),
        }
    }

    #[test]
    fn compares_baseline_vs_mtp_vs_dflash2_receipts() {
        let base = make_receipt("Qwen4-35B-A3B", 50.0, 1.0, 22.0, 100.0);
        let mtp = make_receipt("Qwen4-35B-A3B", 85.0, 1.85, 13.0, 100.0);
        let dflash2 = make_receipt("Qwen4-35B-A3B", 130.0, 3.10, 8.5, 100.0);

        let multi = compare_many(&[
            ("baseline.json".into(), base),
            ("mtp.json".into(), mtp),
            ("dflash2.json".into(), dflash2),
        ])
        .expect("multi compare");

        assert_eq!(multi.comparisons.len(), 2);
        let c_mtp = &multi.comparisons[0];
        let c_df2 = &multi.comparisons[1];

        let df2_agg = c_df2
            .diffs
            .iter()
            .find(|d| d.label == "Coding C1 agg")
            .unwrap();
        assert!((df2_agg.speedup_x.unwrap() - 2.6).abs() < 1e-6);
        assert!((df2_agg.delta_pct - 160.0).abs() < 1e-6);

        let df2_alpha = c_df2
            .diffs
            .iter()
            .find(|d| d.label == "Coding C1 alpha")
            .unwrap();
        assert!((df2_alpha.candidate - 3.10).abs() < 1e-6);

        let mtp_agg = c_mtp
            .diffs
            .iter()
            .find(|d| d.label == "Coding C1 agg")
            .unwrap();
        assert!((mtp_agg.speedup_x.unwrap() - 1.7).abs() < 1e-6);

        let table = format_multi_comparison_table(&multi);
        assert!(table.contains("dflash2.json"));
        assert!(table.contains("2.60x"));
        assert!(table.contains("math pass%"));
    }
}
