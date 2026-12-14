"""Recipe-free CLI runner for ``smelt`` accepting explicit ``recipes: Sequence[Any]``.

Zero plugin discovery and zero environment-variable behavior toggles.
External recipe packages pass their explicit recipe registry tuple directly to
``smelt.cli.main(argv, recipes=...)``.

Subcommands:
- ``plan``: Inspect memory plan, 33-program catalog, strip-packed scratch peak,
  and kernel dispatch breakdown without touching the GPU.
- ``export``: Run the 9-stage preparation pipeline and emit a directory or packed
  16 KiB-aligned ``.safetensors`` ``ingot``.
- ``debug-serve``: Run the diagnostic ``DirectRunner`` (``--direct [--eager]``)
  to exercise step packing, poisoned scratch, and Execution ABI 6 completion records.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from smelt.direct.runner import DirectRequest, DirectRunner
from smelt.preparation.runtime_core import (
    IngotOutputFormat,
    PreparedBuildArtifacts,
    RuntimeCoreExporter,
)
from smelt.preparation.tuning import M5_PRO_ROOFLINE_PROFILE, DeviceProfile


def _gib(nbytes: int) -> float:
    return nbytes / float(1024**3)


def _mib(nbytes: int) -> float:
    return nbytes / float(1024**2)


def _find_recipe(recipes: Sequence[Any], name: str) -> Any:
    for recipe in recipes:
        if getattr(recipe, "name", None) == name:
            return recipe
    available = ", ".join(str(getattr(r, "name", r)) for r in recipes) or "<none>"
    raise KeyError(f"Unknown recipe {name!r} (registered: {available})")


def _resolve_recipe_artifacts(
    recipe: Any,
    *,
    arm_name: str,
    device: DeviceProfile,
    context_limit: int | None = None,
    max_active: int | None = None,
    snapshot_rows: int | None = None,
    checkpoint_path: str | Path | None = None,
    reproduction_args: tuple[str, ...] = (),
) -> PreparedBuildArtifacts:
    """Invoke a caller-provided recipe's explicit preparation hook (zero plugin discovery)."""
    is_impl = getattr(recipe, "is_implemented", True)
    if not is_impl:
        raise NotImplementedError(
            f"Recipe {getattr(recipe, 'name', recipe)!r} is a planned stub and is not yet implemented"
        )

    # Prefer direct callable hook on the recipe object if provided.
    hook = getattr(recipe, "build_prepared_artifacts", None)
    if hook is None:
        mod_path = getattr(recipe, "implemented_module", None)
        if not mod_path:
            raise RuntimeError(
                f"Recipe {getattr(recipe, 'name', recipe)!r} provides neither "
                f"`build_prepared_artifacts` nor `implemented_module`"
            )
        mod = importlib.import_module(mod_path)
        hook = getattr(mod, "build_prepared_artifacts", None)
        if hook is None:
            raise RuntimeError(
                f"Recipe module {mod_path!r} does not export `build_prepared_artifacts`"
            )

    return hook(
        arm_name=arm_name,
        device=device,
        context_limit=context_limit,
        max_active=max_active,
        snapshot_rows=snapshot_rows,
        checkpoint_path=checkpoint_path,
        reproduction_args=reproduction_args,
    )


def _format_plan_text(
    *,
    recipe_name: str,
    arm_name: str,
    artifacts: PreparedBuildArtifacts,
    device: DeviceProfile,
) -> str:
    storage = artifacts.storage
    catalog = artifacts.catalog
    contract = artifacts.contract
    summary = storage.summary()
    breakdown = catalog.kernel_dispatch_breakdown()

    lines: list[str] = []
    lines.append(f"superalloy plan :: recipe={recipe_name}  arm={arm_name}  model={contract.model_id}")
    lines.append(
        f"Hardware Profile: {device.name} ({device.hw_model}, {device.gpu_family}, "
        f"{device.msl_version}, submit={device.submission.mode})"
    )
    lines.append("")

    # Section 1: Memory Plan
    lines.append("=== Memory Plan (CoreStorage + Dynamic Cache Groups) ===")
    lines.append(f"  {'Class / Group':<34} {'Bytes':>16} {'MiB':>10} {'GiB':>8}")
    lines.append("  " + "-" * 72)
    rows = [
        ("PersistentWeights (raw)", summary.persistent_weights_bytes),
        ("PersistentWeights (16 KiB aligned)", summary.persistent_weights_aligned_bytes),
        ("KV_PAGES (dynamic planned)", summary.dynamic_kv_pages_bytes),
        ("STATE_ROWS (ContinuationPool)", summary.dynamic_state_rows_bytes),
        ("RetainedStorage (fixed)", summary.retained_storage_bytes),
        ("ScratchArena (strip-packed peak)", summary.scratch_arena_bytes),
        ("TOTAL SERVING RESIDENCY", summary.total_serving_bytes),
    ]
    for label, nbytes in rows:
        lines.append(
            f"  {label:<34} {nbytes:>16,d} {_mib(nbytes):>10.2f} {_gib(nbytes):>8.3f}"
        )

    ceiling = artifacts.inspection_summary.get("serving_residency_limit_bytes")
    if isinstance(ceiling, int) and ceiling > 0:
        status = "PASS" if summary.total_serving_bytes <= ceiling else "EXCEEDS"
        lines.append(
            f"  Ceiling Check: {_gib(summary.total_serving_bytes):.3f} GiB / "
            f"{_gib(ceiling):.2f} GiB [{status}]"
        )
    lines.append(
        f"  Active Transients: {summary.active_transient_bytes} B "
        f"(retired: {summary.retired_transient_count})"
    )
    lines.append("")

    # Section 2: Program Catalog
    lines.append(f"=== Prepared Program Catalog ({len(catalog)} programs) ===")
    lines.append(
        f"  {'PROGRAM':<28} {'KIND':<18} {'B':>3} {'PREFILL':>8} "
        f"{'2F':>3} {'OPS':>6} {'SCRATCH (MiB)':>14}"
    )
    lines.append("  " + "-" * 86)
    for prog in catalog.programs:
        sig = prog.signature
        scratch_mib = _mib(prog.scratch_plan.peak_bytes) if prog.scratch_plan else 0.0
        dual = "yes" if sig.allows_dual_frame_pipeline else "no"
        lines.append(
            f"  {sig.name:<28} {sig.kind.value:<18} {sig.batch_capacity:>3} "
            f"{sig.prefill_capacity:>8} {dual:>3} {prog.op_count:>6} {scratch_mib:>14.2f}"
        )
    lines.append("")

    # Section 3: Kernel Dispatch Breakdown
    unique_kernels = catalog.unique_kernels()
    total_ops = sum(p.op_count for p in catalog.programs)
    lines.append(
        f"=== Kernel Dispatch Breakdown ({len(unique_kernels)} unique entry points, "
        f"{total_ops:,d} total ops across catalog) ==="
    )
    lines.append(f"  {'ENTRY POINT / OP':<44} {'DISPATCHES':>12}")
    lines.append("  " + "-" * 58)
    for entry_pt, count in breakdown.items():
        lines.append(f"  {entry_pt:<44} {count:>12,d}")

    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smelt",
        description="superalloy recipe-free model preparation CLI (plan / export / debug-serve).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Compute exact memory plan, program catalog, and kernel breakdown.")
    p_plan.add_argument("--recipe", required=True, help="Registered recipe name (e.g. qwen3_dense).")
    p_plan.add_argument("--arm", default="mxfp4", help="Quantization arm name (e.g. bf16, mxfp4, qa8).")
    p_plan.add_argument("--context-limit", type=int, default=None, help="Override context token limit.")
    p_plan.add_argument("--max-active", type=int, default=None, help="Override max concurrent requests.")
    p_plan.add_argument("--snapshot-rows", type=int, default=None, help="Override ContinuationPool snapshot rows.")
    p_plan.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    # export
    p_exp = sub.add_parser("export", help="Run the 9-stage preparation pipeline and emit an ingot.")
    p_exp.add_argument("--recipe", required=True, help="Registered recipe name.")
    p_exp.add_argument("--arm", default="mxfp4", help="Quantization arm name.")
    p_exp.add_argument("--output", required=True, help="Destination directory or .safetensors path.")
    p_exp.add_argument(
        "--format",
        choices=("directory", "packed"),
        default="directory",
        help="Ingot container output format.",
    )
    p_exp.add_argument("--checkpoint", default=None, help="Optional checkpoint directory or .safetensors path.")
    p_exp.add_argument("--context-limit", type=int, default=None, help="Override context token limit.")
    p_exp.add_argument("--max-active", type=int, default=None, help="Override max concurrent requests.")
    p_exp.add_argument("--poison-guard-bytes", type=int, default=0, help="Optional 256 B scratch poison redzone.")
    p_exp.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    # debug-serve
    p_dbg = sub.add_parser(
        "debug-serve",
        help="Diagnostic reference scheduler & step packer (fault isolation only).",
    )
    p_dbg.add_argument("--recipe", required=True, help="Registered recipe name.")
    p_dbg.add_argument("--arm", default="mxfp4", help="Quantization arm name.")
    p_dbg.add_argument("--direct", action="store_true", help="Use diagnostic Python DirectRunner.")
    p_dbg.add_argument("--eager", action="store_true", help="Enable op-by-op eager verification.")
    p_dbg.add_argument(
        "--poison-scratch",
        action="store_true",
        default=True,
        help="Fill ScratchArena with 0x7FC0_DEAD before every step (default: enabled).",
    )
    p_dbg.add_argument("--prompt-tokens", type=int, default=160, help="Synthetic prompt token count.")
    p_dbg.add_argument("--decode-steps", type=int, default=4, help="Max new tokens per request.")
    p_dbg.add_argument("--batch-size", type=int, default=1, help="Number of concurrent diagnostic requests.")
    p_dbg.add_argument("--seed", type=int, default=42, help="Base Philox RNG seed.")
    p_dbg.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    recipes: Sequence[Any] = (),
    device: DeviceProfile = M5_PRO_ROOFLINE_PROFILE,
) -> int:
    """Explicit entry point for ``smelt`` CLI (accepts caller-supplied ``recipes``)."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    parsed = parser.parse_args(args_list)

    try:
        recipe = _find_recipe(recipes, parsed.recipe)
    except KeyError as exc:
        print(f"smelt: {exc}", file=sys.stderr)
        return 2

    if parsed.command == "plan":
        artifacts = _resolve_recipe_artifacts(
            recipe,
            arm_name=parsed.arm,
            device=device,
            context_limit=parsed.context_limit,
            max_active=parsed.max_active,
            snapshot_rows=parsed.snapshot_rows,
            reproduction_args=tuple(args_list),
        )
        artifacts.contract.validate(artifacts.storage)
        if parsed.json:
            payload = {
                "recipe": parsed.recipe,
                "arm": parsed.arm,
                "device": device.to_dict(),
                "storage_summary": artifacts.storage.summary().to_dict(),
                "inspection": dict(artifacts.inspection_summary),
                "program_count": len(artifacts.catalog),
                "programs": [
                    {
                        "name": p.name,
                        "kind": p.kind.value,
                        "batch_capacity": p.signature.batch_capacity,
                        "prefill_capacity": p.signature.prefill_capacity,
                        "allows_dual_frame_pipeline": p.signature.allows_dual_frame_pipeline,
                        "op_count": p.op_count,
                        "scratch_peak_bytes": p.scratch_plan.peak_bytes if p.scratch_plan else 0,
                    }
                    for p in artifacts.catalog.programs
                ],
                "kernel_dispatch_breakdown": artifacts.catalog.kernel_dispatch_breakdown(),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(
                _format_plan_text(
                    recipe_name=parsed.recipe,
                    arm_name=parsed.arm,
                    artifacts=artifacts,
                    device=device,
                )
            )
        return 0

    if parsed.command == "export":
        exporter = RuntimeCoreExporter(
            device=device,
            poison_guard_bytes=parsed.poison_guard_bytes,
        )

        def _build_fn(loader: Any, dev: DeviceProfile) -> PreparedBuildArtifacts:
            return _resolve_recipe_artifacts(
                recipe,
                arm_name=parsed.arm,
                device=dev,
                context_limit=parsed.context_limit,
                max_active=parsed.max_active,
                checkpoint_path=parsed.checkpoint,
                reproduction_args=tuple(args_list),
            )

        result = exporter.export(
            recipe_name=parsed.recipe,
            arm_name=parsed.arm,
            build_fn=_build_fn,
            output_path=parsed.output,
            output_format=IngotOutputFormat(parsed.format),
            checkpoint_path=parsed.checkpoint,
        )
        if parsed.json:
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        else:
            print(
                f"Exported {parsed.recipe} ({parsed.arm}) -> {result.output_path} "
                f"[{result.output_format.value}, {result.program_count} programs, "
                f"scratch={_mib(result.scratch_peak_bytes):.2f} MiB, "
                f"contract_sha256={result.contract_sha256[:16]}...]"
            )
        return 0

    if parsed.command == "debug-serve":
        if not parsed.direct:
            print(
                "smelt debug-serve: pass --direct (and optional --eager) for diagnostic Python replay.",
                file=sys.stderr,
            )
            return 2
        artifacts = _resolve_recipe_artifacts(
            recipe,
            arm_name=parsed.arm,
            device=device,
            reproduction_args=tuple(args_list),
        )
        runner = DirectRunner(
            contract=artifacts.contract,
            storage=artifacts.storage,
            catalog=artifacts.catalog,
            eager=parsed.eager,
            poison_scratch=parsed.poison_scratch,
        )
        requests: list[DirectRequest] = []
        for idx in range(parsed.batch_size):
            prompt = tuple((100 + idx * 7 + t) % artifacts.contract.vocab.vocabulary for t in range(parsed.prompt_tokens))
            req = DirectRequest(
                request_id=f"diag-{idx}",
                prompt_tokens=prompt,
                max_new_tokens=parsed.decode_steps,
                seed=parsed.seed + idx,
                temperature=artifacts.contract.sampling_defaults.temperature,
            )
            runner.admit(req)
            requests.append(req)
        steps = runner.run_until_complete()
        payload = {
            "mode": "direct-eager" if parsed.eager else "direct",
            "recipe": parsed.recipe,
            "arm": parsed.arm,
            "steps_executed": len(steps),
            "all_null_rows_intact": all(s.null_row_intact for s in steps),
            "all_inactive_lanes_intact": all(s.inactive_lanes_intact for s in steps),
            "requests": {r.request_id: r.emitted_tokens for r in requests},
            "steps": [s.to_dict() for s in steps],
        }
        if parsed.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(
                f"debug-serve ({payload['mode']}): {len(steps)} steps, "
                f"null_row_intact={payload['all_null_rows_intact']}, "
                f"inactive_lanes_intact={payload['all_inactive_lanes_intact']}"
            )
            for req in requests:
                print(f"  {req.request_id}: emitted={req.emitted_tokens}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
