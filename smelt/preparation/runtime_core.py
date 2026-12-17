"""Ordered 9-stage preparation pipeline and 16 KiB ``ingot`` exporter.

Orchestrates the exact Hyperflare-mirrored 9-stage pipeline:
1. ``resolve_and_plan``: resolve recipe, arm, capacities, and device profile.
2. ``verify_checkpoint``: validate ``config.json`` and safetensors quant contracts.
3. ``inspect_without_gpu``: compute memory budget & tensor layout purely on CPU.
4. ``load_and_pack_weights``: allocate 16 KiB ``PersistentWeights`` + 128 B strides
   (retiring all ``Transient`` buffers before sizing).
5. ``build_program_catalog``: record complete symbolic ``ProgramCatalog``.
6. ``compile_mtl4_archive``: compile MSL 4.1 kernels via optional ``superalloy_crucible``
   into a fat ``[air64 + applegpu]`` ``MTL4Archive`` (or emit manifest in pure-Python mode).
7. ``strip_pack_scratch``: 1D strip-pack ``ScratchArena`` across all programs.
8. ``validate_contract``: build & validate ``ServingContractSpec`` + Protobuf wire bytes.
9. ``emit_ingot``: write directory-form or packed 16 KiB-aligned ``.safetensors`` ``ingot``.
"""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from smelt.preparation.contract import ServingContractSpec
from smelt.preparation.core_storage import (
    INGOT_PAGE_ALIGN_BYTES,
    CoreStorage,
    StorageClass,
    align_up,
)
from smelt.preparation.persistent import DirectWeightLoader
from smelt.preparation.programs import ProgramCatalog
from smelt.preparation.scratch import CatalogScratchPlan, plan_catalog_scratch
from smelt.preparation.tuning import (
    M5_PRO_ROOFLINE_PROFILE,
    DeviceProfile,
    TuningCache,
    compute_compile_cache_key,
)


class PreparationStage(StrEnum):
    """Exact ordered 9-stage preparation pipeline."""

    RESOLVE_AND_PLAN = "1_resolve_and_plan"
    VERIFY_CHECKPOINT = "2_verify_checkpoint"
    INSPECT_WITHOUT_GPU = "3_inspect_without_gpu"
    LOAD_AND_PACK_WEIGHTS = "4_load_and_pack_weights"
    BUILD_PROGRAM_CATALOG = "5_build_program_catalog"
    COMPILE_MTL4_ARCHIVE = "6_compile_mtl4_archive"
    STRIP_PACK_SCRATCH = "7_strip_pack_scratch"
    VALIDATE_CONTRACT = "8_validate_contract"
    EMIT_INGOT = "9_emit_ingot"


ORDERED_STAGES: tuple[PreparationStage, ...] = tuple(PreparationStage)


class IngotOutputFormat(StrEnum):
    DIRECTORY = "directory"
    PACKED = "packed"


@dataclass(frozen=True, slots=True)
class StageReport:
    stage: PreparationStage
    elapsed_ms: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class PreparedBuildArtifacts:
    """Artifacts supplied by a recipe's preparation hook into the 9-stage pipeline."""

    storage: CoreStorage
    catalog: ProgramCatalog
    contract: ServingContractSpec
    weight_payloads: Mapping[str, bytes] = field(default_factory=dict)
    inspection_summary: Mapping[str, Any] = field(default_factory=dict)
    kernel_sources: Sequence[Mapping[str, Any]] = ()
    program_bundle: Mapping[str, Any] | None = None
    frontend_assets: Mapping[str, bytes] = field(default_factory=dict)
    signing_key_hex: str | None = None
    publisher_id: str | None = None


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Summary returned by ``RuntimeCoreExporter.export()``."""

    output_path: Path
    output_format: IngotOutputFormat
    stages: tuple[StageReport, ...]
    contract_sha256: str
    archive_manifest: dict[str, Any]
    scratch_peak_bytes: int
    program_count: int
    emitted_files: tuple[str, ...]
    used_crucible: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "output_format": self.output_format.value,
            "stages": [s.to_dict() for s in self.stages],
            "contract_sha256": self.contract_sha256,
            "archive_manifest": self.archive_manifest,
            "scratch_peak_bytes": self.scratch_peak_bytes,
            "program_count": self.program_count,
            "emitted_files": list(self.emitted_files),
            "used_crucible": self.used_crucible,
        }


def _try_import_crucible() -> Any | None:
    try:
        import superalloy_crucible  # type: ignore[import-not-found]

        return superalloy_crucible
    except ImportError:
        return None


def write_aligned_ingot_safetensors(
    path: Path,
    tensors: Mapping[str, tuple[str, Sequence[int], bytes]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a strictly 16 KiB-aligned ``.safetensors`` ingot container.

    Guarantees:
    - ``8 + header_len`` is an exact multiple of 16,384 bytes (space-padded JSON header).
    - Every payload tensor starts at an exact 16,384-byte absolute file offset, with
      explicit gap-free ``align.<idx>`` zero-byte padding tensors between unaligned tails
      and the next 16 KiB boundary so ``mmap`` + ``newBufferWithBytesNoCopy:`` succeeds
      directly and strict gap-free safetensors validators pass 100%.
    """
    ordered_names = sorted(tensors.keys())
    header_entries: dict[str, Any] = {}
    if metadata:
        header_entries["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    payload_chunks: list[bytes] = []
    cursor = 0
    pad_idx = 0

    for name in ordered_names:
        dtype, shape, raw = tensors[name]
        if (cursor % INGOT_PAGE_ALIGN_BYTES) != 0:
            rem = INGOT_PAGE_ALIGN_BYTES - (cursor % INGOT_PAGE_ALIGN_BYTES)
            pad_name = f"align.{pad_idx}"
            pad_idx += 1
            header_entries[pad_name] = {
                "dtype": "U8",
                "shape": [rem],
                "data_offsets": [cursor, cursor + rem],
            }
            payload_chunks.append(bytes(rem))
            cursor += rem

        start = cursor
        end = cursor + len(raw)
        header_entries[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [start, end],
        }
        payload_chunks.append(raw)
        cursor = end

    # Pad final payload extent to 16 KiB so mmap length is also page-aligned.
    if cursor > 0 and (cursor % INGOT_PAGE_ALIGN_BYTES) != 0:
        rem = INGOT_PAGE_ALIGN_BYTES - (cursor % INGOT_PAGE_ALIGN_BYTES)
        pad_name = f"align.{pad_idx}"
        header_entries[pad_name] = {
            "dtype": "U8",
            "shape": [rem],
            "data_offsets": [cursor, cursor + rem],
        }
        payload_chunks.append(bytes(rem))
        cursor += rem

    raw_json = json.dumps(header_entries, separators=(",", ":"), sort_keys=True).encode("utf-8")
    total_prefix = align_up(8 + len(raw_json), INGOT_PAGE_ALIGN_BYTES)
    header_pad = total_prefix - (8 + len(raw_json))
    padded_json = raw_json + (b" " * header_pad)
    assert (8 + len(padded_json)) % INGOT_PAGE_ALIGN_BYTES == 0

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(padded_json)))
        f.write(padded_json)
        for chunk in payload_chunks:
            f.write(chunk)
    return path


class RuntimeCoreExporter:
    """Orchestrates the 9-stage preparation pipeline into a directory or packed ``ingot``."""

    def __init__(
        self,
        *,
        device: DeviceProfile = M5_PRO_ROOFLINE_PROFILE,
        tuning_cache: TuningCache | None = None,
        poison_guard_bytes: int = 0,
    ) -> None:
        self.device = device
        self.tuning_cache = tuning_cache or TuningCache()
        self.poison_guard_bytes = poison_guard_bytes
        self._crucible = _try_import_crucible()

    def export(
        self,
        *,
        recipe_name: str,
        arm_name: str,
        build_fn: Callable[[DirectWeightLoader | None, DeviceProfile], PreparedBuildArtifacts],
        output_path: str | Path,
        output_format: IngotOutputFormat = IngotOutputFormat.DIRECTORY,
        checkpoint_path: str | Path | None = None,
        signing_key_hex: str | None = None,
        publisher_id: str | None = None,
        use_crucible: bool | None = None,
    ) -> ExportResult:
        """Execute all 9 stages in exact order and emit the validated ``ingot``."""
        out_path = Path(output_path)
        stages: list[StageReport] = []

        # Stage 1: resolve_and_plan
        t0 = time.perf_counter()
        if not recipe_name or not arm_name:
            raise ValueError("recipe_name and arm_name must be non-empty")
        stages.append(
            StageReport(
                stage=PreparationStage.RESOLVE_AND_PLAN,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                details={
                    "recipe": recipe_name,
                    "arm": arm_name,
                    "device": self.device.hardware_identity,
                    "submission_mode": self.device.submission.mode,
                },
            )
        )

        # Stage 2: verify_checkpoint
        t0 = time.perf_counter()
        loader: DirectWeightLoader | None = None
        verify_info: dict[str, Any] = {"mode": "synthetic_plan_only"}
        if checkpoint_path is not None:
            loader = DirectWeightLoader(checkpoint_path)
            q_report = loader.validate_config_quant_contract()
            verify_info = {
                "mode": "checkpoint",
                "path": str(checkpoint_path),
                "tensor_count": len(loader.tensor_names()),
                "payload_bytes": loader.total_payload_bytes(),
                "quant_validation": q_report,
            }
        stages.append(
            StageReport(
                stage=PreparationStage.VERIFY_CHECKPOINT,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                details=verify_info,
            )
        )

        # Stage 3: inspect_without_gpu + Stage 4 & 5 via recipe build_fn
        t0 = time.perf_counter()
        artifacts = build_fn(loader, self.device)
        storage = artifacts.storage
        catalog = artifacts.catalog
        contract = artifacts.contract
        stages.append(
            StageReport(
                stage=PreparationStage.INSPECT_WITHOUT_GPU,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                details=dict(artifacts.inspection_summary),
            )
        )

        # Stage 4: verify PersistentWeights alignment & zero active transients
        t0 = time.perf_counter()
        storage.assert_no_active_transients()
        persistent_recs = storage.allocations_by_class(StorageClass.PERSISTENT_WEIGHTS)
        stages.append(
            StageReport(
                stage=PreparationStage.LOAD_AND_PACK_WEIGHTS,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                details={
                    "persistent_allocations": len(persistent_recs),
                    "persistent_aligned_bytes": sum(r.aligned_nbytes for r in persistent_recs),
                    "materialized_payloads": len(artifacts.weight_payloads),
                },
            )
        )

        # Stage 5: build_program_catalog
        t0 = time.perf_counter()
        unique_kernels = catalog.unique_kernels()
        stages.append(
            StageReport(
                stage=PreparationStage.BUILD_PROGRAM_CATALOG,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                details={
                    "program_count": len(catalog),
                    "unique_kernels": len(unique_kernels),
                    "total_ops": sum(p.op_count for p in catalog.programs),
                },
            )
        )

        # Stage 6: compile_mtl4_archive
        t0 = time.perf_counter()
        archive_entries: list[dict[str, Any]] = []
        for k_name, entry_pt in unique_kernels:
            cache_key = compute_compile_cache_key(
                kernel_name=k_name,
                entry_point=entry_pt,
                required_threads_per_threadgroup=128,
                device=self.device,
            )
            cached = self.tuning_cache.get(cache_key)
            if cached is None:
                record = {
                    "kernel_name": k_name,
                    "entry_point": entry_pt,
                    "cache_key": cache_key,
                    "msl_version": self.device.msl_version,
                    "capture_binaries_only": True,
                }
                self.tuning_cache.put(cache_key, record)
                cached = record
            archive_entries.append(cached)

        used_crucible = False
        archive_bytes: bytes = b""
        compiled_archive_dir: tempfile.TemporaryDirectory[str] | None = None
        compiled_archive_path: Path | None = None
        crucible_archive_report: dict[str, Any] | None = None

        has_kernel_sources = bool(artifacts.kernel_sources)
        if use_crucible is True and self._crucible is None:
            raise RuntimeError(
                "superalloy_crucible is not installed, but use_crucible=True was requested"
            )

        try:
            if (
                use_crucible is not False
                and has_kernel_sources
                and self._crucible is not None
                and hasattr(self._crucible, "compile_mtl4_archive")
            ):
                compiled_archive_dir = tempfile.TemporaryDirectory(prefix="superalloy_mtl4_")
                compiled_archive_path = Path(compiled_archive_dir.name) / "kernels.mtl4archive"
                source_specs = [dict(src) for src in artifacts.kernel_sources]
                crucible_archive_report = dict(
                    self._crucible.compile_mtl4_archive(source_specs, str(compiled_archive_path))
                )
                used_crucible = True
                archive_manifest = {
                    "kernel_count": len(crucible_archive_report.get("pipelines", [])),
                    "used_crucible": True,
                    "archive_nbytes": crucible_archive_report["raw_nbytes"],
                    "archive_sha256": crucible_archive_report["raw_sha256"],
                    "compressed_nbytes": crucible_archive_report["compressed_nbytes"],
                    "compressed_payload_id": crucible_archive_report["compressed_payload_id"],
                    "chunk_nbytes": crucible_archive_report["chunk_nbytes"],
                    "chunk_sha256": crucible_archive_report["chunk_sha256"],
                    "pipelines": crucible_archive_report["pipelines"],
                    "entries": archive_entries,
                }
            else:
                # Pure-Python deterministic manifest payload for synthetic plan-only exports.
                archive_bytes = json.dumps(
                    {
                        "format": "superalloy-mtl4archive-manifest-v1",
                        "msl_version": self.device.msl_version,
                        "device_identity": self.device.hardware_identity,
                        "capture_binaries_only": True,
                        "entries": archive_entries,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                archive_manifest = {
                    "kernel_count": len(archive_entries),
                    "used_crucible": False,
                    "archive_nbytes": len(archive_bytes),
                    "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
                    "entries": archive_entries,
                }

            stages.append(
                StageReport(
                    stage=PreparationStage.COMPILE_MTL4_ARCHIVE,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    details={
                        "kernel_count": archive_manifest["kernel_count"],
                        "used_crucible": used_crucible,
                        "archive_sha256": archive_manifest["archive_sha256"],
                    },
                )
            )

            # Stage 7: strip_pack_scratch
            t0 = time.perf_counter()
            arena = storage.allocate_scratch_arena()
            program_reqs = {
                prog.name: prog.scratch_requests
                for prog in catalog.programs
                if prog.scratch_requests
            }
            scratch_peak = arena.nbytes
            catalog_scratch: CatalogScratchPlan | None = None
            if program_reqs:
                catalog_scratch = plan_catalog_scratch(
                    program_reqs,
                    allocation_id=arena.id,
                    poison_guard_bytes=self.poison_guard_bytes,
                    align_peak_to=INGOT_PAGE_ALIGN_BYTES,
                )
                scratch_peak = max(scratch_peak, catalog_scratch.peak_bytes)
                storage.update_scratch_arena_bytes(scratch_peak)
            elif any(p.scratch_plan is not None for p in catalog.programs):
                for p in catalog.programs:
                    if p.scratch_plan is not None:
                        p.scratch_plan.verify_non_overlapping()
                        scratch_peak = max(scratch_peak, p.scratch_plan.peak_bytes)
                storage.update_scratch_arena_bytes(scratch_peak)

            stages.append(
                StageReport(
                    stage=PreparationStage.STRIP_PACK_SCRATCH,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    details={
                        "scratch_allocation_id": arena.id,
                        "scratch_peak_bytes": storage.allocate_scratch_arena().nbytes,
                        "poison_guard_bytes": self.poison_guard_bytes,
                    },
                )
            )

            # Stage 8: validate_contract
            t0 = time.perf_counter()
            contract.validate(storage)
            contract_pb = contract.to_protobuf_bytes()
            contract_dict = contract.to_dict()
            contract_json = json.dumps(contract_dict, indent=2, sort_keys=True).encode("utf-8")
            contract_sha256 = hashlib.sha256(contract_pb).hexdigest()
            stages.append(
                StageReport(
                    stage=PreparationStage.VALIDATE_CONTRACT,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    details={
                        "contract_pb_bytes": len(contract_pb),
                        "contract_sha256": contract_sha256,
                        "execution_abi": contract.execution_abi,
                        "model_contract_version": contract.model_contract_version,
                        "payload_format_version": contract.payload_format_version,
                    },
                )
            )

            # Stage 9: emit_ingot
            t0 = time.perf_counter()
            emitted: list[str] = []
            resolved_signing_key = signing_key_hex or artifacts.signing_key_hex
            resolved_publisher_id = publisher_id or artifacts.publisher_id
            should_use_crucible_export = (
                use_crucible is not False
                and self._crucible is not None
                and hasattr(self._crucible, "export_ingot")
                and (
                    use_crucible is True
                    or compiled_archive_path is not None
                    or resolved_signing_key is not None
                    or resolved_publisher_id is not None
                )
            )
            emit_details: dict[str, Any] = {}

            if should_use_crucible_export:
                crucible_payload = dict(contract_dict)
                crucible_payload["rank"] = storage.rank
                crucible_payload["hardware_identity"] = self.device.hardware_identity
                crucible_payload["allocations"] = [
                    r.to_dict() for r in storage.exportable_allocations()
                ]
                program_bundle_json = (
                    json.dumps(artifacts.program_bundle, sort_keys=True)
                    if artifacts.program_bundle is not None
                    else None
                )
                frontend_assets = (
                    dict(artifacts.frontend_assets) if artifacts.frontend_assets else None
                )
                speculative_arg = (
                    contract.speculative.to_dict()
                    if contract.speculative is not None
                    else None
                )
                export_meta = dict(
                    self._crucible.export_ingot(
                        json.dumps(crucible_payload, sort_keys=True),
                        dict(artifacts.weight_payloads),
                        str(compiled_archive_path) if compiled_archive_path is not None else None,
                        str(out_path),
                        output_format.value,
                        resolved_signing_key,
                        resolved_publisher_id,
                        program_bundle_json,
                        frontend_assets,
                        speculative_arg,
                    )
                )
                out_path = Path(export_meta["output_path"])
                used_crucible = True
                contract_sha256 = str(export_meta["contract_sha256"])
                if output_format is IngotOutputFormat.DIRECTORY:
                    emitted = sorted(
                        str(p.relative_to(out_path))
                        for p in out_path.rglob("*")
                        if p.is_file()
                    )
                else:
                    emitted = [out_path.name]
                if hasattr(self._crucible, "release_page_cache"):
                    self._crucible.release_page_cache([str(out_path)])
                emit_details["crucible_export"] = export_meta
            else:
                allocations_json = json.dumps(
                    {
                        "rank": storage.rank,
                        "allocations": [r.to_dict() for r in storage.exportable_allocations()],
                        "summary": storage.summary().to_dict(),
                    },
                    indent=2,
                    sort_keys=True,
                ).encode("utf-8")

                if output_format is IngotOutputFormat.DIRECTORY:
                    out_path.mkdir(parents=True, exist_ok=True)
                    (out_path / "contract.pb").write_bytes(contract_pb)
                    (out_path / "contract.json").write_bytes(contract_json)
                    (out_path / "allocations.json").write_bytes(allocations_json)
                    (out_path / "archive.mtl4archive").write_bytes(archive_bytes)
                    emitted.extend(
                        ["contract.pb", "contract.json", "allocations.json", "archive.mtl4archive"]
                    )
                    if artifacts.weight_payloads:
                        tensors_map = {
                            name: ("U8", (len(raw),), raw)
                            for name, raw in artifacts.weight_payloads.items()
                        }
                        write_aligned_ingot_safetensors(
                            out_path / "weights.safetensors",
                            tensors_map,
                            metadata={
                                "format": "superalloy-ingot-v2",
                                "model_id": contract.model_id,
                                "contract_sha256": contract_sha256,
                            },
                        )
                        emitted.append("weights.safetensors")
                else:
                    packed_file = (
                        out_path
                        if out_path.suffix == ".safetensors"
                        else out_path.with_suffix(".safetensors")
                    )
                    tensors_map = {
                        "ingot.contract.pb": ("U8", (len(contract_pb),), contract_pb),
                        "ingot.allocations.json": ("U8", (len(allocations_json),), allocations_json),
                        "ingot.archive.mtl4": ("U8", (len(archive_bytes),), archive_bytes),
                    }
                    for name, raw in artifacts.weight_payloads.items():
                        tensors_map[f"weights.{name}"] = ("U8", (len(raw),), raw)
                    write_aligned_ingot_safetensors(
                        packed_file,
                        tensors_map,
                        metadata={
                            "format": "superalloy-ingot-v2-packed",
                            "model_id": contract.model_id,
                            "contract_sha256": contract_sha256,
                            "payload_format_version": str(contract.payload_format_version),
                        },
                    )
                    out_path = packed_file
                    emitted.append(packed_file.name)

            emit_details.update(
                {
                    "output_format": output_format.value,
                    "output_path": str(out_path),
                    "emitted_files": emitted,
                    "used_crucible": should_use_crucible_export,
                }
            )
            stages.append(
                StageReport(
                    stage=PreparationStage.EMIT_INGOT,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    details=emit_details,
                )
            )
        finally:
            if compiled_archive_dir is not None:
                compiled_archive_dir.cleanup()

        return ExportResult(
            output_path=out_path,
            output_format=output_format,
            stages=tuple(stages),
            contract_sha256=contract_sha256,
            archive_manifest=archive_manifest,
            scratch_peak_bytes=storage.allocate_scratch_arena().nbytes,
            program_count=len(catalog),
            emitted_files=tuple(emitted),
            used_crucible=used_crucible,
        )


__all__ = [
    "ExportResult",
    "IngotOutputFormat",
    "ORDERED_STAGES",
    "PreparationStage",
    "PreparedBuildArtifacts",
    "RuntimeCoreExporter",
    "StageReport",
    "write_aligned_ingot_safetensors",
]
