"""Declarative ``CheckpointOverlay`` carrier+overlay loader (Hyperflare ``#475`` / ``#802``).

.. important::
   ``CheckpointOverlay`` is the **export-time** declarative carrier + sidecar-overlay
   checkpoint packaging contract (for CSF scale sidecars, calibrated weight patches, or
   static dense-trunk overlays). It is strictly distinct from Week 4's **runtime**
   ``#505`` ``CoreParameter`` (``VALUE_SOURCE_CORE_PARAMETER = 43``) per-request DUO
   steering sidecars (``jmni-cortex`` / ``WARMIND``).

Design & fail-closed invariants:
- Canonical relative POSIX path validation (rejects absolute paths, ``..`` traversal,
  backslashes, and symlinks/paths escaping the overlay root).
- Streaming SHA-256 digest verification for every overlay file with a declared digest.
- Strict safetensors framing validation on both carrier and overlay shards.
- Fail-closed duplicate-key detection across overlays (two overlays may never silently
  overwrite each other).
- Fail-closed shape/dtype/unknown-key validation against the carrier checkpoint and any
  declared ``expected_shapes`` / ``expected_dtypes`` contracts.
- Optional lazy CSF scale expansion via ``smelt.quant.csf`` (``csf_32x2_v1`` & legacy slab
  ``csf``) without duplicating unchanged carrier weights.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from smelt.preparation.loaders.safetensors_hf import (
    SAFETENSORS_DTYPE_ITEMSIZE,
    SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    HFSafetensorsLoader,
    LoadedTensorMeta,
)
from smelt.preparation.persistent import CheckpointContractError
from smelt.quant.csf import (
    CSF_ENCODING_32X2_V1,
    CSF_ENCODING_SLAB,
    reconstruct_csf_scale_from_tensors,
)

OVERLAY_SCHEMA_V1: str = "superalloy-checkpoint-overlay-v1"
SUPPORTED_OVERLAY_SCHEMAS: frozenset[str] = frozenset(
    {OVERLAY_SCHEMA_V1, "hyperflare-checkpoint-overlay-v1"}
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA256_CHUNK_BYTES: int = 1024 * 1024  # 1 MiB streaming digest chunks


class OverlayContractError(CheckpointContractError):
    """Raised when a ``CheckpointOverlay`` manifest, digest, path, or tensor contract fails."""


def _validate_relative_posix_path(
    raw: str,
    *,
    field_name: str,
    allow_empty: bool = False,
    allow_dot: bool = False,
) -> str:
    """Validate canonical relative POSIX path (no leading ``/``, ``\\``, or ``..``)."""
    if not isinstance(raw, str):
        raise OverlayContractError(f"{field_name} must be a string, got {type(raw).__name__}")
    if raw == "":
        if allow_empty:
            return ""
        raise OverlayContractError(f"{field_name} must not be empty")
    if "\\" in raw:
        raise OverlayContractError(f"{field_name} must use POSIX '/' separators, got {raw!r}")
    if raw.startswith("/"):
        raise OverlayContractError(f"{field_name} must be a relative POSIX path, got {raw!r}")
    if raw == ".":
        if allow_dot:
            return "."
        raise OverlayContractError(f"{field_name} must name a concrete relative path, got '.'")
    parts = raw.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise OverlayContractError(
                f"{field_name} contains non-canonical or traversal segment in {raw!r}"
            )
    return raw


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase hex SHA-256 digest of ``path`` using 1 MiB streaming chunks."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File does not exist for SHA-256 verification: {file_path}")
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class OverlayEntry:
    """One overlay ``.safetensors`` file declared inside a ``CheckpointOverlaySpec``."""

    path: str
    sha256: str | None = None
    role: str = "weights"
    allow_new_keys: bool = True
    require_shape_match: bool = True
    require_dtype_match: bool = False
    expected_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    expected_dtypes: dict[str, str] = field(default_factory=dict)
    csf_targets: dict[str, tuple[int, ...]] = field(default_factory=dict)

    def validate(self) -> None:
        _validate_relative_posix_path(self.path, field_name="OverlayEntry.path")
        if self.sha256 is not None:
            if not isinstance(self.sha256, str) or not _SHA256_HEX_RE.match(self.sha256.lower()):
                raise OverlayContractError(
                    f"OverlayEntry({self.path!r}): sha256 must be 64 hex chars, got {self.sha256!r}"
                )
        if not isinstance(self.role, str) or not self.role.strip():
            raise OverlayContractError(f"OverlayEntry({self.path!r}): role must be non-empty")
        for key, shape in self.expected_shapes.items():
            if not isinstance(shape, tuple) or any(
                not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape
            ):
                raise OverlayContractError(
                    f"OverlayEntry({self.path!r}): invalid expected_shapes[{key!r}]={shape!r}"
                )
        for key, dtype in self.expected_dtypes.items():
            if dtype not in SAFETENSORS_DTYPE_ITEMSIZE:
                raise OverlayContractError(
                    f"OverlayEntry({self.path!r}): invalid expected_dtypes[{key!r}]={dtype!r}"
                )
        for key, shape in self.csf_targets.items():
            if (
                not isinstance(shape, tuple)
                or len(shape) not in (2, 3)
                or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape)
            ):
                raise OverlayContractError(
                    f"OverlayEntry({self.path!r}): csf_targets[{key!r}] must be a positive 2D/3D shape, got {shape!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "path": self.path,
            "role": self.role,
            "allow_new_keys": self.allow_new_keys,
            "require_shape_match": self.require_shape_match,
            "require_dtype_match": self.require_dtype_match,
        }
        if self.sha256 is not None:
            out["sha256"] = self.sha256.lower()
        if self.expected_shapes:
            out["expected_shapes"] = {k: list(v) for k, v in sorted(self.expected_shapes.items())}
        if self.expected_dtypes:
            out["expected_dtypes"] = dict(sorted(self.expected_dtypes.items()))
        if self.csf_targets:
            out["csf_targets"] = {k: list(v) for k, v in sorted(self.csf_targets.items())}
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OverlayEntry:
        if not isinstance(data, Mapping):
            raise OverlayContractError("Overlay entry must be a JSON object")
        if "path" not in data:
            raise OverlayContractError("Overlay entry missing required field 'path'")
        raw_shapes = data.get("expected_shapes") or {}
        if not isinstance(raw_shapes, Mapping):
            raise OverlayContractError("Overlay entry 'expected_shapes' must be an object")
        expected_shapes = {str(k): tuple(int(d) for d in v) for k, v in raw_shapes.items()}

        raw_dtypes = data.get("expected_dtypes") or {}
        if not isinstance(raw_dtypes, Mapping):
            raise OverlayContractError("Overlay entry 'expected_dtypes' must be an object")
        expected_dtypes = {str(k): str(v) for k, v in raw_dtypes.items()}

        raw_csf = data.get("csf_targets") or {}
        if not isinstance(raw_csf, Mapping):
            raise OverlayContractError("Overlay entry 'csf_targets' must be an object")
        csf_targets = {str(k): tuple(int(d) for d in v) for k, v in raw_csf.items()}

        entry = cls(
            path=str(data["path"]),
            sha256=str(data["sha256"]).lower() if data.get("sha256") is not None else None,
            role=str(data.get("role", "weights")),
            allow_new_keys=bool(data.get("allow_new_keys", True)),
            require_shape_match=bool(data.get("require_shape_match", True)),
            require_dtype_match=bool(data.get("require_dtype_match", False)),
            expected_shapes=expected_shapes,
            expected_dtypes=expected_dtypes,
            csf_targets=csf_targets,
        )
        entry.validate()
        return entry


@dataclass(frozen=True, slots=True)
class CheckpointOverlaySpec:
    """Declarative export-time carrier + overlay checkpoint manifest (Hyperflare ``#475/#802``)."""

    carrier_path: str = "."
    overlays: tuple[OverlayEntry, ...] = ()
    schema: str = OVERLAY_SCHEMA_V1
    assets_subdir: str = ""
    required_files: tuple[str, ...] = ()
    expand_csf: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.schema not in SUPPORTED_OVERLAY_SCHEMAS:
            raise OverlayContractError(
                f"Unsupported CheckpointOverlay schema {self.schema!r}; "
                f"expected one of {sorted(SUPPORTED_OVERLAY_SCHEMAS)}"
            )
        _validate_relative_posix_path(
            self.carrier_path, field_name="CheckpointOverlaySpec.carrier_path", allow_dot=True
        )
        _validate_relative_posix_path(
            self.assets_subdir, field_name="CheckpointOverlaySpec.assets_subdir", allow_empty=True
        )
        seen_paths: set[str] = set()
        for entry in self.overlays:
            entry.validate()
            if entry.path in seen_paths:
                raise OverlayContractError(
                    f"Duplicate overlay file path in manifest: {entry.path!r}"
                )
            seen_paths.add(entry.path)
        for req in self.required_files:
            _validate_relative_posix_path(req, field_name="CheckpointOverlaySpec.required_files")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema": self.schema,
            "carrier_path": self.carrier_path,
            "assets_subdir": self.assets_subdir,
            "required_files": list(self.required_files),
            "expand_csf": self.expand_csf,
            "overlays": [e.to_dict() for e in self.overlays],
            "metadata": dict(self.metadata),
        }

    def to_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckpointOverlaySpec:
        if not isinstance(data, Mapping):
            raise OverlayContractError("CheckpointOverlay manifest must be a JSON object")
        raw_overlays = data.get("overlays")
        if not isinstance(raw_overlays, list):
            raise OverlayContractError("CheckpointOverlay manifest 'overlays' must be a list")
        overlays = tuple(OverlayEntry.from_dict(item) for item in raw_overlays)

        raw_req = data.get("required_files") or []
        if not isinstance(raw_req, list):
            raise OverlayContractError("CheckpointOverlay manifest 'required_files' must be a list")
        required_files = tuple(str(r) for r in raw_req)

        raw_meta = data.get("metadata") or {}
        if not isinstance(raw_meta, Mapping):
            raise OverlayContractError("CheckpointOverlay manifest 'metadata' must be an object")

        spec = cls(
            carrier_path=str(data.get("carrier_path", ".")),
            overlays=overlays,
            schema=str(data.get("schema", OVERLAY_SCHEMA_V1)),
            assets_subdir=str(data.get("assets_subdir", "")),
            required_files=required_files,
            expand_csf=bool(data.get("expand_csf", False)),
            metadata=dict(raw_meta),
        )
        spec.validate()
        return spec

    @classmethod
    def from_json(cls, manifest_path: str | Path) -> CheckpointOverlaySpec:
        p = Path(manifest_path)
        if not p.is_file():
            raise FileNotFoundError(f"CheckpointOverlay manifest does not exist: {p}")
        try:
            parsed = json.loads(p.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OverlayContractError(f"Malformed CheckpointOverlay JSON at {p}: {exc}") from exc
        return cls.from_dict(parsed)


@dataclass(frozen=True, slots=True)
class _ExpandedCsfBinding:
    """Lazy binding for a CSF-encoded scale tensor reconstructed on demand from an overlay."""

    logical_name: str
    overlay_index: int
    overlay_rel_path: str
    csf_prefix: str
    encoding: str
    component_keys: tuple[str, ...]
    target_shape: tuple[int, ...]  # [R, C] or [E, N, C]
    meta: LoadedTensorMeta


def _resolve_within_root(root_dir: Path, rel_posix: str, *, label: str) -> Path:
    resolved_root = root_dir.resolve()
    candidate = (resolved_root / rel_posix).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise OverlayContractError(
            f"{label} path {rel_posix!r} escapes root directory {resolved_root}"
        ) from exc
    return candidate


def _collect_csf_groups(
    overlay_loader: HFSafetensorsLoader,
) -> list[tuple[str, str, tuple[str, ...]]]:
    """Identify CSF scale groups ``(csf_prefix, encoding, component_keys)`` inside an overlay."""
    names = overlay_loader.tensor_names()
    name_set = set(names)
    groups: list[tuple[str, str, tuple[str, ...]]] = []

    for name in names:
        if name.endswith(".csf32_bases"):
            prefix = name[: -len(".csf32_bases")]
            required = (
                f"{prefix}.csf32_bases",
                f"{prefix}.csf32_codes",
                f"{prefix}.csf32_page_bases",
                f"{prefix}.csf32_offsets",
                f"{prefix}.csf32_exceptions",
            )
            missing = [k for k in required if k not in name_set]
            if missing:
                raise OverlayContractError(
                    f"Incomplete csf_32x2_v1 group for {prefix!r} in overlay {overlay_loader.root}: "
                    f"missing {missing}"
                )
            groups.append((prefix, CSF_ENCODING_32X2_V1, required))
        elif name.endswith(".csf_bases"):
            prefix = name[: -len(".csf_bases")]
            sel_key = (
                f"{prefix}.csf_selectors"
                if f"{prefix}.csf_selectors" in name_set
                else f"{prefix}.csf_codes"
            )
            exc_key = f"{prefix}.csf_exceptions"
            missing = [k for k in (sel_key, exc_key) if k not in name_set]
            if missing:
                raise OverlayContractError(
                    f"Incomplete legacy slab csf group for {prefix!r} in overlay {overlay_loader.root}: "
                    f"missing {missing}"
                )
            comps = [name, sel_key, exc_key]
            if f"{prefix}.csf_slab_offsets" in name_set:
                comps.append(f"{prefix}.csf_slab_offsets")
            groups.append((prefix, CSF_ENCODING_SLAB, tuple(comps)))

    return groups


def _strip_scale_suffix(csf_prefix: str) -> str:
    for suffix in (".weight_scale", ".scales", ".scale", "_scales"):
        if csf_prefix.endswith(suffix):
            return csf_prefix[: -len(suffix)]
    return csf_prefix


def _infer_csf_logical_name_and_shape(
    *,
    csf_prefix: str,
    encoding: str,
    entry: OverlayEntry,
    overlay_loader: HFSafetensorsLoader,
    carrier_loader: HFSafetensorsLoader,
) -> tuple[str, tuple[int, ...]]:
    """Determine ``(logical_tensor_name, target_shape)`` for a CSF overlay group."""
    # 1. Determine logical tensor name
    if csf_prefix in entry.csf_targets:
        logical_name = csf_prefix
    elif any(csf_prefix.endswith(s) for s in (".weight_scale", ".scales", ".scale", "_scales")):
        logical_name = csf_prefix
    elif f"{csf_prefix}.weight_scale" in entry.csf_targets or carrier_loader.has_tensor(
        f"{csf_prefix}.weight_scale"
    ):
        logical_name = f"{csf_prefix}.weight_scale"
    elif f"{csf_prefix}_scales" in entry.csf_targets or carrier_loader.has_tensor(
        f"{csf_prefix}_scales"
    ):
        logical_name = f"{csf_prefix}_scales"
    else:
        logical_name = f"{csf_prefix}.weight_scale"

    # 2. Explicit csf_targets declaration wins
    for key in (logical_name, csf_prefix):
        if key in entry.csf_targets:
            return logical_name, entry.csf_targets[key]

    # 3. Overlay safetensors __metadata__["csf_shapes"] JSON map if present
    meta_shapes_raw = overlay_loader.metadata.get("csf_shapes")
    if meta_shapes_raw:
        try:
            meta_shapes = json.loads(meta_shapes_raw)
        except json.JSONDecodeError as exc:
            raise OverlayContractError(
                f"Malformed __metadata__['csf_shapes'] in {overlay_loader.root}: {exc}"
            ) from exc
        if isinstance(meta_shapes, Mapping):
            for key in (logical_name, csf_prefix):
                if key in meta_shapes:
                    shape = tuple(int(d) for d in meta_shapes[key])
                    return logical_name, shape

    # 4. Existing carrier scale tensor with identical logical name
    if carrier_loader.has_tensor(logical_name):
        c_meta = carrier_loader.tensor_meta(logical_name)
        if len(c_meta.shape) in (2, 3):
            return logical_name, c_meta.shape

    # 5. Infer from companion weight tensor in overlay or carrier + CSF bases/codes
    base_prefix = _strip_scale_suffix(csf_prefix)
    w_meta: LoadedTensorMeta | None = None
    for w_cand in (f"{base_prefix}.weight", f"{base_prefix}_blocks"):
        if overlay_loader.has_tensor(w_cand):
            w_meta = overlay_loader.tensor_meta(w_cand)
            break
        if carrier_loader.has_tensor(w_cand):
            w_meta = carrier_loader.tensor_meta(w_cand)
            break

    if w_meta is not None and w_meta.dtype == "U8":
        bases_key = f"{csf_prefix}.csf32_bases" if encoding == CSF_ENCODING_32X2_V1 else f"{csf_prefix}.csf_bases"
        bases_rows = int(overlay_loader.tensor_meta(bases_key).shape[0])
        if len(w_meta.shape) == 4 and w_meta.shape[-1] == 16:
            # OpenAI gpt-oss [E, N, K/32, 16] -> MXFP4 [E, N, K/32]
            e, n, g, _ = w_meta.shape
            if e * n == bases_rows:
                return logical_name, (e, n, g)
        elif len(w_meta.shape) in (2, 3):
            lead = w_meta.shape[:-1]
            k_logical = int(w_meta.shape[-1]) * 2
            if math.prod(lead) == bases_rows:
                # Check if NVFP4 (weight_scale_2 present) vs MXFP4 (g32)
                is_nvfp4 = (
                    overlay_loader.has_tensor(f"{base_prefix}.weight_scale_2")
                    or carrier_loader.has_tensor(f"{base_prefix}.weight_scale_2")
                    or overlay_loader.has_tensor(f"{base_prefix}.weight_global_scale")
                    or carrier_loader.has_tensor(f"{base_prefix}.weight_global_scale")
                )
                group_size = 16 if is_nvfp4 else 32
                if k_logical % group_size == 0:
                    return logical_name, (*lead, k_logical // group_size)

    raise OverlayContractError(
        f"Cannot determine target shape for CSF overlay tensor {csf_prefix!r}; "
        f"declare it in OverlayEntry.csf_targets or __metadata__['csf_shapes']"
    )


class CheckpointOverlayLoader:
    """Unified lazy tensor view pairing a base carrier checkpoint with validated overlay files."""

    def __init__(
        self,
        spec: CheckpointOverlaySpec,
        *,
        root_dir: str | Path,
        expand_csf: bool | None = None,
        max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    ) -> None:
        spec.validate()
        self.spec = spec
        self.root_dir = Path(root_dir).resolve()
        if not self.root_dir.exists():
            raise FileNotFoundError(f"CheckpointOverlay root_dir does not exist: {self.root_dir}")
        self.expand_csf: bool = spec.expand_csf if expand_csf is None else bool(expand_csf)
        self.max_header_bytes = max_header_bytes

        self.carrier_root: Path = _resolve_within_root(
            self.root_dir, spec.carrier_path, label="carrier_path"
        )
        self.assets_root: Path = (
            _resolve_within_root(self.carrier_root, spec.assets_subdir, label="assets_subdir")
            if spec.assets_subdir
            else self.carrier_root
        )

        # Verify required_files inventory fail-closed (Hyperflare #475/#802).
        for req in spec.required_files:
            req_path = _resolve_within_root(self.assets_root, req, label="required_file")
            if not req_path.is_file():
                raise OverlayContractError(
                    f"Missing required checkpoint file {req!r} under {self.assets_root}"
                )

        self._carrier: HFSafetensorsLoader = HFSafetensorsLoader(
            self.carrier_root, max_header_bytes=max_header_bytes
        )
        self._overlay_loaders: list[tuple[OverlayEntry, HFSafetensorsLoader]] = []
        self._verified_digests: dict[str, str] = {}
        # Maps logical tensor name -> overlay index (raw overlay tensor)
        self._overlay_raw_map: dict[str, int] = {}
        # Maps logical tensor name -> lazy CSF expansion binding
        self._overlay_csf_map: dict[str, _ExpandedCsfBinding] = {}
        # Unified resolved tensor metadata view
        self._resolved_meta: dict[str, LoadedTensorMeta] = {}
        self._overridden: list[str] = []
        self._added: list[str] = []
        self._closed: bool = False

        try:
            self._attach_overlays()
        except Exception:
            self.close()
            raise

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        expand_csf: bool | None = None,
        max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    ) -> CheckpointOverlayLoader:
        p = Path(manifest_path)
        spec = CheckpointOverlaySpec.from_json(p)
        return cls(
            spec,
            root_dir=p.parent,
            expand_csf=expand_csf,
            max_header_bytes=max_header_bytes,
        )

    def _attach_overlays(self) -> None:
        # Start with carrier tensors (zero duplication).
        for meta in self._carrier.iter_tensor_meta():
            self._resolved_meta[meta.name] = meta

        claimed_by_overlay: dict[str, str] = {}  # tensor_name -> overlay entry.path

        for idx, entry in enumerate(self.spec.overlays):
            ov_path = _resolve_within_root(self.root_dir, entry.path, label="overlay")
            if not ov_path.is_file():
                raise OverlayContractError(
                    f"Overlay file {entry.path!r} does not exist at {ov_path}"
                )

            if entry.sha256 is not None:
                actual_sha = compute_file_sha256(ov_path)
                expected_sha = entry.sha256.lower()
                if actual_sha != expected_sha:
                    raise OverlayContractError(
                        f"SHA-256 digest mismatch for overlay {entry.path!r}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
                self._verified_digests[entry.path] = actual_sha

            ov_loader = HFSafetensorsLoader(ov_path, max_header_bytes=self.max_header_bytes)
            self._overlay_loaders.append((entry, ov_loader))

            consumed_csf_components: set[str] = set()
            overlay_visible_metas: dict[str, LoadedTensorMeta] = {}

            if self.expand_csf:
                for csf_prefix, encoding, comp_keys in _collect_csf_groups(ov_loader):
                    logical_name, target_shape = _infer_csf_logical_name_and_shape(
                        csf_prefix=csf_prefix,
                        encoding=encoding,
                        entry=entry,
                        overlay_loader=ov_loader,
                        carrier_loader=self._carrier,
                    )
                    bases_meta = ov_loader.tensor_meta(comp_keys[0])
                    expected_rows = math.prod(target_shape[:-1])
                    if bases_meta.shape != (expected_rows,):
                        raise OverlayContractError(
                            f"CSF bases {comp_keys[0]!r} shape {bases_meta.shape} disagrees "
                            f"with target shape {target_shape} (expected {expected_rows} rows)"
                        )
                    synth_meta = LoadedTensorMeta(
                        name=logical_name,
                        dtype="U8",
                        shape=target_shape,
                        nbytes=math.prod(target_shape),
                        file_path=ov_path,
                        byte_offset=bases_meta.byte_offset,
                        quant_type=f"csf_expanded:{encoding}",
                    )
                    if logical_name in overlay_visible_metas:
                        raise OverlayContractError(
                            f"Conflicting duplicate logical tensor {logical_name!r} within overlay {entry.path!r}"
                        )
                    overlay_visible_metas[logical_name] = synth_meta
                    self._overlay_csf_map[logical_name] = _ExpandedCsfBinding(
                        logical_name=logical_name,
                        overlay_index=idx,
                        overlay_rel_path=entry.path,
                        csf_prefix=csf_prefix,
                        encoding=encoding,
                        component_keys=comp_keys,
                        target_shape=target_shape,
                        meta=synth_meta,
                    )
                    consumed_csf_components.update(comp_keys)

            for meta in ov_loader.iter_tensor_meta():
                if meta.name in consumed_csf_components:
                    continue
                if meta.name in overlay_visible_metas:
                    raise OverlayContractError(
                        f"Conflicting tensor {meta.name!r} collides with CSF-expanded target in {entry.path!r}"
                    )
                overlay_visible_metas[meta.name] = meta

            # Verify declared expected_shapes / expected_dtypes fail-closed.
            for exp_name, exp_shape in entry.expected_shapes.items():
                if exp_name not in overlay_visible_metas:
                    raise OverlayContractError(
                        f"Overlay {entry.path!r} missing declared expected tensor {exp_name!r}"
                    )
                actual_shape = overlay_visible_metas[exp_name].shape
                if actual_shape != exp_shape:
                    raise OverlayContractError(
                        f"Overlay {entry.path!r} tensor {exp_name!r} shape {actual_shape} "
                        f"!= expected {exp_shape}"
                    )

            for exp_name, exp_dtype in entry.expected_dtypes.items():
                if exp_name not in overlay_visible_metas:
                    raise OverlayContractError(
                        f"Overlay {entry.path!r} missing declared expected tensor {exp_name!r}"
                    )
                actual_dtype = overlay_visible_metas[exp_name].dtype
                if actual_dtype != exp_dtype:
                    raise OverlayContractError(
                        f"Overlay {entry.path!r} tensor {exp_name!r} dtype {actual_dtype!r} "
                        f"!= expected {exp_dtype!r}"
                    )

            # Validate against duplicate keys across overlays and against carrier schema.
            for name, meta in overlay_visible_metas.items():
                if name in claimed_by_overlay:
                    raise OverlayContractError(
                        f"Conflicting duplicate overlay tensor {name!r} in both "
                        f"{claimed_by_overlay[name]!r} and {entry.path!r}"
                    )
                claimed_by_overlay[name] = entry.path

                if self._carrier.has_tensor(name):
                    c_meta = self._carrier.tensor_meta(name)
                    if entry.require_shape_match and meta.shape != c_meta.shape:
                        raise OverlayContractError(
                            f"Overlay {entry.path!r} tensor {name!r} shape {meta.shape} "
                            f"does not match carrier shape {c_meta.shape}"
                        )
                    if entry.require_dtype_match and meta.dtype != c_meta.dtype:
                        raise OverlayContractError(
                            f"Overlay {entry.path!r} tensor {name!r} dtype {meta.dtype!r} "
                            f"does not match carrier dtype {c_meta.dtype!r}"
                        )
                    self._overridden.append(name)
                else:
                    if not entry.allow_new_keys:
                        raise OverlayContractError(
                            f"Overlay {entry.path!r} introduced unknown tensor {name!r} "
                            f"not present in carrier checkpoint (allow_new_keys=False)"
                        )
                    self._added.append(name)

                if name not in self._overlay_csf_map:
                    self._overlay_raw_map[name] = idx
                self._resolved_meta[name] = meta

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._carrier.close()
        finally:
            for _entry, loader in self._overlay_loaders:
                loader.close()
            self._overlay_loaders.clear()

    def __enter__(self) -> CheckpointOverlayLoader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def config(self) -> dict[str, Any]:
        return self._carrier.config

    @property
    def auxiliary_files(self) -> dict[str, Path]:
        return self._carrier.auxiliary_files

    @property
    def verified_digests(self) -> dict[str, str]:
        return dict(self._verified_digests)

    def list_tensors(self) -> tuple[str, ...]:
        """Return sorted logical tensor names across carrier + overlays (no duplication)."""
        return tuple(sorted(self._resolved_meta.keys()))

    def has_tensor(self, name: str) -> bool:
        return name in self._resolved_meta

    def tensor_meta(self, name: str) -> LoadedTensorMeta:
        if name not in self._resolved_meta:
            raise KeyError(f"Tensor {name!r} not found in carrier or overlays")
        return self._resolved_meta[name]

    def tensor_source(self, name: str) -> str:
        """Identify whether ``name`` resolves from ``'carrier'``, ``'overlay:<path>'``, or ``'overlay_csf:<path>'``."""
        if name not in self._resolved_meta:
            raise KeyError(f"Tensor {name!r} not found in carrier or overlays")
        if name in self._overlay_csf_map:
            return f"overlay_csf:{self._overlay_csf_map[name].overlay_rel_path}"
        if name in self._overlay_raw_map:
            entry = self.spec.overlays[self._overlay_raw_map[name]]
            return f"overlay:{entry.path}"
        return "carrier"

    def overridden_tensors(self) -> tuple[str, ...]:
        return tuple(sorted(self._overridden))

    def added_tensors(self) -> tuple[str, ...]:
        return tuple(sorted(self._added))

    def read_tensor(self, name: str, *, as_float32: bool = False) -> np.ndarray:
        """Lazily read one tensor, resolving overlay (and CSF expansion) over carrier."""
        if self._closed:
            raise RuntimeError("CheckpointOverlayLoader is closed")
        if name not in self._resolved_meta:
            raise KeyError(f"Tensor {name!r} not found in carrier or overlays")

        if name in self._overlay_csf_map:
            binding = self._overlay_csf_map[name]
            _entry, ov_loader = self._overlay_loaders[binding.overlay_index]
            csf_tensors = {
                k: ov_loader.get_tensor(k, as_float32=False) for k in binding.component_keys
            }
            rows = math.prod(binding.target_shape[:-1])
            cols = int(binding.target_shape[-1])
            recon = reconstruct_csf_scale_from_tensors(
                binding.csf_prefix,
                csf_tensors,
                rows=rows,
                cols=cols,
                encoding=binding.encoding,
            )
            if len(binding.target_shape) == 3:
                recon = recon.reshape(binding.target_shape)
            if as_float32:
                return recon.astype(np.float32)
            return recon

        if name in self._overlay_raw_map:
            _entry, ov_loader = self._overlay_loaders[self._overlay_raw_map[name]]
            return ov_loader.get_tensor(name, as_float32=as_float32)

        return self._carrier.get_tensor(name, as_float32=as_float32)

    def iter_tensors(
        self,
        names: Iterable[str] | None = None,
        *,
        as_float32: bool = False,
    ) -> Iterator[tuple[str, np.ndarray]]:
        target_names = self.list_tensors() if names is None else names
        for name in target_names:
            yield name, self.read_tensor(name, as_float32=as_float32)


def open_checkpoint_overlay(
    spec_or_manifest: CheckpointOverlaySpec | str | Path,
    *,
    root_dir: str | Path | None = None,
    expand_csf: bool | None = None,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> CheckpointOverlayLoader:
    """Open a declarative ``CheckpointOverlay`` from a JSON manifest path or programmatic spec."""
    if isinstance(spec_or_manifest, CheckpointOverlaySpec):
        if root_dir is None:
            raise ValueError("root_dir is required when opening a programmatic CheckpointOverlaySpec")
        return CheckpointOverlayLoader(
            spec_or_manifest,
            root_dir=root_dir,
            expand_csf=expand_csf,
            max_header_bytes=max_header_bytes,
        )
    return CheckpointOverlayLoader.from_manifest(
        spec_or_manifest,
        expand_csf=expand_csf,
        max_header_bytes=max_header_bytes,
    )


__all__ = [
    "OVERLAY_SCHEMA_V1",
    "SUPPORTED_OVERLAY_SCHEMAS",
    "CheckpointOverlayLoader",
    "CheckpointOverlaySpec",
    "OverlayContractError",
    "OverlayEntry",
    "compute_file_sha256",
    "open_checkpoint_overlay",
]
