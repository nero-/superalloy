"""Core boundary enforcement tests for superalloy (1:1 mirror of Hyperflare's test_core_boundary.py).

Enforces the 3-repo acyclic dependency DAG (`grain` <- `superalloy` <- `alloys`):
1. `smelt/components/` contains strictly `__init__.py` and the 13 `forge`-ABI modules.
2. `smelt/` has no `recipes/` directory and never imports `alloys` or `qualify`.
3. `pyproject.toml` never depends on `alloys` or `qualify`.
4. All Rust/C/ObjC++ crates in `superalloy` never reference `alloys` or model/recipe names.
"""

from __future__ import annotations

import ast
import importlib
import re
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SMELT_ROOT = REPO_ROOT / "smelt"
SMELT_COMPONENTS_DIR = SMELT_ROOT / "components"

ALLOWED_SMELT_COMPONENT_MODULES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "capacity.py",
        "collectives.py",
        "completion.py",
        "engram.py",
        "grain_sampling.py",
        "logprobs.py",
        "ngram_delivery.py",
        "readiness.py",
        "sampling.py",
        "state.py",
        "state_transfer.py",
        "vision_delivery.py",
        "vision_state.py",
    }
)

FORBIDDEN_PYTHON_TOP_LEVEL_IMPORTS: frozenset[str] = frozenset({"alloys", "qualify"})

RUST_CRATE_DIRS: tuple[str, ...] = (
    "flux",
    "quench",
    "ingot",
    "temper",
    "temper-mgr",
    "forge",
    "lattice",
    "crucible",
    "superalloy",
    "superalloy-cli",
)

RUST_SCAN_SUFFIXES: frozenset[str] = frozenset({".rs", ".toml", ".h", ".hpp", ".c", ".cc", ".mm", ".proto"})

FORBIDDEN_RUST_PATTERN = re.compile(
    r"\b("
    r"alloys|"
    r"qwen3_dense|qwen4_moe|gpt_oss|inkling2|glm53|deepseek41|"
    r"qwen3|qwen4|gpt-oss|inkling-2|glm-5|deepseek-v4"
    r")\b",
    re.IGNORECASE,
)


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(
        p
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts
    )


def _extract_imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                roots.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Call):
            # Detect dynamic importlib.import_module("alloys...") or __import__("alloys...")
            func_name = None
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name in {"import_module", "__import__"} and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    roots.add(arg0.value.split(".", 1)[0])
    return roots


def test_smelt_components_exact_allowlist() -> None:
    """`smelt/components/` must hold strictly `__init__.py` and the 13 `forge`-ABI modules."""
    assert SMELT_COMPONENTS_DIR.is_dir(), f"Missing {SMELT_COMPONENTS_DIR}"
    entries = {
        p.name
        for p in SMELT_COMPONENTS_DIR.iterdir()
        if p.name != "__pycache__" and not p.name.startswith(".")
    }
    subdirs = [
        p.name
        for p in SMELT_COMPONENTS_DIR.iterdir()
        if p.is_dir() and p.name != "__pycache__"
    ]
    assert not subdirs, f"Unexpected subdirectories in smelt/components/: {subdirs}"
    assert entries == ALLOWED_SMELT_COMPONENT_MODULES, (
        f"smelt/components/ drift detected.\n"
        f"  Extra:   {sorted(entries - ALLOWED_SMELT_COMPONENT_MODULES)}\n"
        f"  Missing: {sorted(ALLOWED_SMELT_COMPONENT_MODULES - entries)}"
    )


def test_smelt_has_no_recipes_directory() -> None:
    """No `recipes/` directory may exist anywhere inside `smelt/`."""
    recipe_dirs = [p for p in SMELT_ROOT.rglob("recipes") if p.is_dir()]
    assert not recipe_dirs, f"Forbidden recipes/ directory inside smelt/: {recipe_dirs}"


def test_smelt_never_imports_alloys_or_qualify() -> None:
    """Every Python module under `smelt/` must be completely free of `alloys` and `qualify` imports."""
    py_files = _iter_python_files(SMELT_ROOT)
    assert py_files, "Expected Python files under smelt/"
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported = _extract_imported_roots(tree)
        bad = imported & FORBIDDEN_PYTHON_TOP_LEVEL_IMPORTS
        if bad:
            violations.append(f"{path.relative_to(REPO_ROOT)}: imports {sorted(bad)}")
    assert not violations, "Forbidden imports in smelt/:\n" + "\n".join(violations)


def test_pyproject_never_depends_on_alloys_or_qualify() -> None:
    """`pyproject.toml` must never declare `alloys` or `qualify` as a dependency."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), "Missing root pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project", {})
    all_deps: list[str] = list(project.get("dependencies", []))
    for extra_deps in project.get("optional-dependencies", {}).values():
        all_deps.extend(extra_deps)
    for dep in all_deps:
        pkg = re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0].strip().lower()
        assert pkg not in FORBIDDEN_PYTHON_TOP_LEVEL_IMPORTS, (
            f"pyproject.toml must not depend on `{pkg}` (entry: `{dep}`)"
        )


def test_rust_crates_never_reference_alloys_or_recipe_names() -> None:
    """Rust/ObjC++/C crates in `superalloy` must contain zero references to `alloys` or recipe names."""
    scanned = 0
    violations: list[str] = []
    for crate_name in RUST_CRATE_DIRS:
        crate_dir = REPO_ROOT / crate_name
        if not crate_dir.is_dir():
            continue
        for path in sorted(crate_dir.rglob("*")):
            if not path.is_file() or "target" in path.parts:
                continue
            if path.suffix.lower() not in RUST_SCAN_SUFFIXES:
                continue
            scanned += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                match = FORBIDDEN_RUST_PATTERN.search(line)
                if match:
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{lineno}: matched `{match.group(0)}`"
                    )
    assert scanned > 0, "Expected at least one Rust/C/ObjC++ crate file to scan"
    assert not violations, "Forbidden recipe/alloys references in core crates:\n" + "\n".join(
        violations
    )


def test_smelt_component_contracts_validate() -> None:
    """All 13 forge-ABI modules import cleanly and enforce their core invariants."""
    from smelt.components import FORGE_ABI_MODULES
    from smelt.components.capacity import ModelCapacity, VisionCapacity
    from smelt.components.completion import CompletionCursor, CompletionRecordLayout
    from smelt.components.sampling import DefaultSamplingParameters
    from smelt.components.state import ContinuationPoolLayout, StateRegion
    from smelt.components.vision_delivery import (
        ImageLayoutSelector,
        ImagePreprocessorSelector,
        VisionDeliveryContract,
    )

    assert len(FORGE_ABI_MODULES) == 13
    for mod_name in FORGE_ABI_MODULES:
        mod = importlib.import_module(f"smelt.components.{mod_name}")
        assert mod is not None

    # Capacity defaults & validation
    cap = ModelCapacity(
        max_active=4,
        context_limit=32_768,
        page_tokens=64,
        state_rows_per_request=1,
        completion_token_capacity=0,
        vision=VisionCapacity(),
    )
    cap.validate()
    assert cap.resolved_completion_token_capacity() == 8
    assert cap.lane_capacity() == 4

    # Completion record layout & cursor
    rec = CompletionRecordLayout(lane_capacity=4, token_capacity=0)
    assert rec.shape == (2, 4, 24)
    assert CompletionCursor(lag_tokens=None).compute(100) == -1
    assert CompletionCursor(lag_tokens=4).compute(10) == 6
    assert CompletionCursor(lag_tokens=4).compute(2) == 0

    # ContinuationPool 256 B alignment & row-0 null-row guard
    pool = ContinuationPoolLayout(
        total_rows=16,
        execution_rows=4,
        row_bytes=1024,
        regions=(
            StateRegion("recurrent", 0, 512),
            StateRegion("hidden", 512, 256),
        ),
    )
    pool.validate()
    assert pool.snapshot_rows == 11
    with pytest.raises(ValueError):
        ContinuationPoolLayout(total_rows=1, execution_rows=1, row_bytes=256).validate()
    with pytest.raises(ValueError):
        ContinuationPoolLayout(
            total_rows=4,
            execution_rows=1,
            row_bytes=512,
            regions=(StateRegion("bad_align", 128, 64),),
        ).validate()

    # Sampling temperature > 0 guard
    DefaultSamplingParameters(temperature=0.7, top_p=0.95).validate()
    with pytest.raises(ValueError):
        DefaultSamplingParameters(temperature=0.0).validate()

    # Vision enum 0 rejection
    VisionDeliveryContract(
        preprocessor=ImagePreprocessorSelector.STANDARD_RGB_RESIZE,
        layout=ImageLayoutSelector.PATCH_FLAT_NHWC,
        max_image_pixels=1024 * 1024,
    ).validate()
    with pytest.raises(ValueError):
        VisionDeliveryContract(
            preprocessor=ImagePreprocessorSelector.UNSPECIFIED,
            layout=ImageLayoutSelector.PATCH_FLAT_NHWC,
            max_image_pixels=1024,
        ).validate()
