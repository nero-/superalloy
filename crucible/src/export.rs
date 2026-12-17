//! Contract JSON -> Protobuf `PreparedContract` translation, 16 KiB-aligned `.safetensors`
//! `ingot` export (directory & packed forms) with embedded zstd-chunked `MTL4Archive` and
//! Ed25519 `ProtectedCore` signing, plus strict Rust `superalloy-ingot` verification.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::{SigningKey, VerifyingKey};
use prost::Message;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use superalloy_ingot::proto::{
    Allocation, AllocationOffset, ArgBinding, ArgBindingTarget, CacheGeometry, CompletionCursor,
    ContinuationLayout, CoreBody, CoreParameterSpec, DefaultSamplingParameters, DeploymentBody,
    DynamicCapacityGroup, DynamicSizing, EmbeddingTableDesc, ExecutableKind, FrontendAsset,
    FrontendContract, GraphContract, ImageLayoutKind, ImagePreprocessorKind, Initializer,
    InputIndexing, PagePlane, PayloadDescriptor, PayloadRole, PayloadSlice, PayloadUse,
    ProgramKind, PublisherMetadata, RankBody, ReasoningParser, ReasoningParserKind, RelocationKind,
    SamplingFloatRange, SamplingIntRange, SamplingRanges, ScalePlaneDescriptor, ServingContract,
    SpeculativeContract, StartupTuningProgram, StateAccess, StateAccessKind, StateRegion,
    StorageClass, TensorDType, TensorDescriptor, ToolParser, ToolParserKind, TunedBinding,
    TypedRelocation, ValueBinding, ValueSource, VisionCapacity, VocabContract,
};
use superalloy_ingot::{
    build_inspect_report, cache_geometry_fingerprint, encode_executable, key_fingerprint,
    resolve_completion_token_capacity, sha256_bytes, sign_protected_core,
    verify_and_decode_executable, write_directory_ingot, write_packed_ingot, ContainerForm,
    CoreClaim, IngotContainer, NamedPayload, PreparedContract, PublisherProfile,
    PublisherTrustStore, SpeculativeInspect, VerifiedCore, INGOT_ALIGNMENT,
    SUPPORTED_PAYLOAD_FORMAT_VERSION,
};

use crate::error::CrucibleError;

/// Generate a fresh Ed25519 keypair using OS CSPRNG (`arc4random_buf` on macOS).
/// Returns `(signing_key_hex, verifying_key_hex)` (each 64 lowercase hex chars = 32 bytes).
pub fn generate_ed25519_keypair_native() -> Result<(String, String), CrucibleError> {
    let mut seed = [0u8; 32];
    fill_os_random(&mut seed)?;
    let signing_key = SigningKey::from_bytes(&seed);
    let verifying_key = signing_key.verifying_key();
    Ok((
        hex::encode(signing_key.to_bytes()),
        hex::encode(verifying_key.to_bytes()),
    ))
}

fn fill_os_random(buf: &mut [u8]) -> Result<(), CrucibleError> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn arc4random_buf(buf: *mut libc::c_void, nbytes: libc::size_t);
        }
        // SAFETY: `buf` is a valid mutable byte slice of length `buf.len()`.
        unsafe {
            arc4random_buf(buf.as_mut_ptr().cast::<libc::c_void>(), buf.len());
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        use std::io::Read;
        let mut f = fs::File::open("/dev/urandom")
            .map_err(|e| CrucibleError::io("open /dev/urandom", e))?;
        f.read_exact(buf)
            .map_err(|e| CrucibleError::io("read /dev/urandom", e))?;
        Ok(())
    }
}

/// Summary returned by `export_ingot`.
#[derive(Debug, Clone, Serialize)]
pub struct ExportIngotReport {
    pub output_path: String,
    pub output_format: String,
    pub core_id_hex: String,
    pub contract_sha256: String,
    pub deployment_id: String,
    pub publisher_namespace: String,
    pub public_key_hex: String,
    pub signer_fingerprint_hex: String,
    pub ephemeral_dev_key: bool,
    pub payload_count: usize,
    pub payload_ids: BTreeMap<String, String>,
    pub has_mtl4_archive: bool,
    pub archive_raw_nbytes: u64,
    pub archive_compressed_nbytes: u64,
    pub archive_chunk_count: usize,
    pub has_program_bundle: bool,
    pub program_bundle_raw_nbytes: u64,
    pub program_bundle_compressed_nbytes: u64,
    pub program_bundle_chunk_count: usize,
    pub asset_count: usize,
    pub alignment_bytes: usize,
}

/// Validate that `program_bundle_json` conforms to `SerializedProgramBundle` (`version == 1`).
fn validate_program_bundle_json(raw_json: &str) -> Result<Vec<u8>, CrucibleError> {
    let val: Value = serde_json::from_str(raw_json)?;
    let obj = val.as_object().ok_or_else(|| {
        CrucibleError::Contract("program_bundle_json root must be a JSON object".to_string())
    })?;
    let version = obj.get("version").and_then(Value::as_u64).ok_or_else(|| {
        CrucibleError::Contract("program_bundle_json missing uint `version`".to_string())
    })?;
    if version != 1 {
        return Err(CrucibleError::Contract(format!(
            "unsupported program_bundle_json version {version} (expected 1)"
        )));
    }
    let pipelines = obj.get("pipelines").and_then(Value::as_array).ok_or_else(|| {
        CrucibleError::Contract("program_bundle_json missing array `pipelines`".to_string())
    })?;
    for (idx, p) in pipelines.iter().enumerate() {
        let pobj = p.as_object().ok_or_else(|| {
            CrucibleError::Contract(format!("program_bundle.pipelines[{idx}] must be an object"))
        })?;
        if pobj.get("fn_name").and_then(Value::as_str).is_none_or(str::is_empty) {
            return Err(CrucibleError::Contract(format!(
                "program_bundle.pipelines[{idx}] missing non-empty `fn_name`"
            )));
        }
        if pobj.get("archive_label").and_then(Value::as_str).is_none() {
            return Err(CrucibleError::Contract(format!(
                "program_bundle.pipelines[{idx}] missing string `archive_label`"
            )));
        }
    }
    let programs = obj.get("programs").and_then(Value::as_array).ok_or_else(|| {
        CrucibleError::Contract("program_bundle_json missing array `programs`".to_string())
    })?;
    for (idx, prog) in programs.iter().enumerate() {
        let pobj = prog.as_object().ok_or_else(|| {
            CrucibleError::Contract(format!("program_bundle.programs[{idx}] must be an object"))
        })?;
        if pobj.get("name").and_then(Value::as_str).is_none_or(str::is_empty) {
            return Err(CrucibleError::Contract(format!(
                "program_bundle.programs[{idx}] missing non-empty `name`"
            )));
        }
        let ops = pobj.get("ops").and_then(Value::as_array).ok_or_else(|| {
            CrucibleError::Contract(format!("program_bundle.programs[{idx}] missing array `ops`"))
        })?;
        for (op_idx, op) in ops.iter().enumerate() {
            let tag = op
                .as_object()
                .and_then(|m| m.get("op"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CrucibleError::Contract(format!(
                        "program_bundle.programs[{idx}].ops[{op_idx}] missing `op` tag"
                    ))
                })?;
            match tag {
                "compute_dispatch" | "buffer_copy" | "buffer_fill" => {}
                other => {
                    return Err(CrucibleError::Contract(format!(
                        "program_bundle.programs[{idx}].ops[{op_idx}] unknown op `{other}`"
                    )));
                }
            }
        }
    }
    Ok(serde_json::to_vec(&val)?)
}

/// Export a validated, signed 16 KiB-aligned `ingot` container (`directory` or `packed` form).
#[allow(clippy::too_many_arguments)]
pub fn export_ingot_native(
    contract_json: &str,
    payloads: &BTreeMap<String, Vec<u8>>,
    archive_path: Option<&Path>,
    output_path: &Path,
    output_format: &str,
    signing_key_hex: Option<&str>,
    publisher_id: Option<&str>,
    program_bundle_json: Option<&str>,
    frontend_assets: Option<&BTreeMap<String, Vec<u8>>>,
) -> Result<ExportIngotReport, CrucibleError> {
    export_ingot_native_with_speculative(
        contract_json,
        payloads,
        archive_path,
        output_path,
        output_format,
        signing_key_hex,
        publisher_id,
        program_bundle_json,
        frontend_assets,
        None,
    )
}

/// Export a validated, signed 16 KiB-aligned `ingot` container with an optional explicit
/// [`SpeculativeContract`] JSON override (backward-compatible extension of `export_ingot_native`).
#[allow(clippy::too_many_arguments)]
pub fn export_ingot_native_with_speculative(
    contract_json: &str,
    payloads: &BTreeMap<String, Vec<u8>>,
    archive_path: Option<&Path>,
    output_path: &Path,
    output_format: &str,
    signing_key_hex: Option<&str>,
    publisher_id: Option<&str>,
    program_bundle_json: Option<&str>,
    frontend_assets: Option<&BTreeMap<String, Vec<u8>>>,
    speculative_json: Option<&str>,
) -> Result<ExportIngotReport, CrucibleError> {
    let payload_slices: BTreeMap<String, &[u8]> = payloads
        .iter()
        .map(|(k, v)| (k.clone(), v.as_slice()))
        .collect();
    let asset_slices: Option<BTreeMap<String, &[u8]>> = frontend_assets.map(|m| {
        m.iter()
            .map(|(k, v)| (k.clone(), v.as_slice()))
            .collect()
    });
    export_ingot_native_slices(
        contract_json,
        &payload_slices,
        archive_path,
        output_path,
        output_format,
        signing_key_hex,
        publisher_id,
        program_bundle_json,
        asset_slices.as_ref(),
        speculative_json,
    )
}

/// Zero-copy slice-based ingot exporter: hashes and streams weight payloads directly from
/// caller-pinned slices (e.g. Python `PyBuffer<u8>`) without cloning multi-10 GiB buffers.
#[allow(clippy::too_many_arguments)]
pub fn export_ingot_native_slices<'a>(
    contract_json: &str,
    payloads: &BTreeMap<String, &'a [u8]>,
    archive_path: Option<&Path>,
    output_path: &Path,
    output_format: &str,
    signing_key_hex: Option<&str>,
    publisher_id: Option<&str>,
    program_bundle_json: Option<&str>,
    frontend_assets: Option<&BTreeMap<String, &'a [u8]>>,
    speculative_json: Option<&str>,
) -> Result<ExportIngotReport, CrucibleError> {
    let form = match output_format.trim().to_ascii_lowercase().as_str() {
        "directory" | "dir" => ContainerForm::Directory,
        "packed" | "file" => ContainerForm::Packed,
        other => {
            return Err(CrucibleError::InvalidArg(format!(
                "unsupported output_format `{other}` (expected `directory` or `packed`)"
            )))
        }
    };

    let root: Value = serde_json::from_str(contract_json)?;
    let obj = root.as_object().ok_or_else(|| {
        CrucibleError::Contract("contract_json root must be a JSON object".to_string())
    })?;

    // Compute content-addressed payload IDs (SHA-256) and deduplicate identical byte blobs
    // WITHOUT cloning the underlying weight slices.
    let mut name_to_pid: BTreeMap<String, [u8; 32]> = BTreeMap::new();
    let mut unique_payloads: Vec<([u8; 32], String, String, Cow<'a, [u8]>)> = Vec::new();
    let mut seen_pids: HashSet<[u8; 32]> = HashSet::new();
    let mut payload_ids_hex: BTreeMap<String, String> = BTreeMap::new();

    for (name, &raw) in payloads {
        let pid = sha256_bytes(raw);
        name_to_pid.insert(name.clone(), pid);
        payload_ids_hex.insert(name.clone(), hex::encode(pid));
        if seen_pids.insert(pid) {
            let safe = sanitize_payload_name(name);
            let dir_rel = format!("weights/{safe}.safetensors");
            let packed_name = format!("weights.{safe}");
            unique_payloads.push((pid, dir_rel, packed_name, Cow::Borrowed(raw)));
        }
    }

    let (mut serving, allocations, initializers, meta) =
        parse_contract_and_rank(obj, payloads, &name_to_pid)?;

    if let Some(spec_str) = speculative_json.map(str::trim).filter(|s| !s.is_empty()) {
        let parsed = if spec_str.starts_with('{') {
            let val: Value = serde_json::from_str(spec_str)?;
            let sobj = val.as_object().ok_or_else(|| {
                CrucibleError::Contract("speculative JSON must be an object".to_string())
            })?;
            parse_speculative(sobj)?
        } else {
            SpeculativeContract {
                method: spec_str.to_string(),
                draft_tokens: 0,
                ring_entries: 0,
                target_layer_ids: Vec::new(),
                ple_storage: "none".to_string(),
                valid_vocabulary: 0,
            }
        };
        serving.speculative = Some(parsed);
    }

    // Strictly validate via `superalloy-ingot`'s PreparedContract::validate().
    let prepared = PreparedContract::new(serving.clone(), allocations.clone(), initializers.clone());
    prepared.validate()?;

    let contract_pb = serving.encode_to_vec();
    let contract_sha256 = hex::encode(sha256_bytes(&contract_pb));

    // Optional fat MTL4Archive -> 4 MiB zstd chunks via `superalloy-ingot`.
    let mut rank_payload_descs: Vec<PayloadDescriptor> = unique_payloads
        .iter()
        .map(|(pid, _, _, bytes)| PayloadDescriptor {
            id: pid.to_vec(),
            nbytes: bytes.len() as u64,
        })
        .collect();

    let mut rank_resources = Vec::new();
    let mut has_mtl4_archive = false;
    let mut archive_raw_nbytes = 0u64;
    let mut archive_compressed_nbytes = 0u64;
    let mut archive_chunk_count = 0usize;

    if let Some(arch_path) = archive_path {
        let raw_archive = fs::read(arch_path)
            .map_err(|e| CrucibleError::io("read mtl4archive for export", e))?;
        if raw_archive.is_empty() {
            return Err(CrucibleError::InvalidArg(format!(
                "archive file `{}` is empty",
                arch_path.display()
            )));
        }
        let encoded = encode_executable(1, ExecutableKind::Mtl4Archive, &raw_archive)?;
        has_mtl4_archive = true;
        archive_raw_nbytes = raw_archive.len() as u64;
        archive_compressed_nbytes = encoded.compressed_bytes.len() as u64;
        archive_chunk_count = encoded.resource.chunk_sha256.len();

        let arch_pid = encoded.payload_id;
        payload_ids_hex.insert("mtl4_archive".to_string(), hex::encode(arch_pid));
        if seen_pids.insert(arch_pid) {
            let safe_dep = sanitize_payload_name(&meta.deployment_id);
            let dir_rel = format!("deployments/{safe_dep}/rank-{}/archive.safetensors", meta.rank);
            let packed_name = format!("deployments.{safe_dep}.rank-{}.archive", meta.rank);
            rank_payload_descs.push(PayloadDescriptor {
                id: arch_pid.to_vec(),
                nbytes: encoded.compressed_bytes.len() as u64,
            });
            unique_payloads.push((arch_pid, dir_rel, packed_name, Cow::Owned(encoded.compressed_bytes)));
        }
        rank_resources.push(encoded.resource);
    }

    // Optional SerializedProgramBundle JSON -> 4 MiB zstd chunks as ExecutableKind::Program.
    let mut has_program_bundle = false;
    let mut program_bundle_raw_nbytes = 0u64;
    let mut program_bundle_compressed_nbytes = 0u64;
    let mut program_bundle_chunk_count = 0usize;

    if let Some(bundle_str) = program_bundle_json.map(str::trim).filter(|s| !s.is_empty()) {
        let canonical_bundle = validate_program_bundle_json(bundle_str)?;
        let encoded = encode_executable(2, ExecutableKind::Program, &canonical_bundle)?;
        has_program_bundle = true;
        program_bundle_raw_nbytes = canonical_bundle.len() as u64;
        program_bundle_compressed_nbytes = encoded.compressed_bytes.len() as u64;
        program_bundle_chunk_count = encoded.resource.chunk_sha256.len();

        let prog_pid = encoded.payload_id;
        payload_ids_hex.insert("program_bundle".to_string(), hex::encode(prog_pid));
        if seen_pids.insert(prog_pid) {
            let safe_dep = sanitize_payload_name(&meta.deployment_id);
            let dir_rel = format!(
                "deployments/{safe_dep}/rank-{}/programs.safetensors",
                meta.rank
            );
            let packed_name = format!("deployments.{safe_dep}.rank-{}.programs", meta.rank);
            rank_payload_descs.push(PayloadDescriptor {
                id: prog_pid.to_vec(),
                nbytes: encoded.compressed_bytes.len() as u64,
            });
            unique_payloads.push((prog_pid, dir_rel, packed_name, Cow::Owned(encoded.compressed_bytes)));
        }
        rank_resources.push(encoded.resource);
    }

    // Optional SHA-256 authenticated FrontendAssets (`tokenizer.json`, `chat_template.jinja`, etc.).
    let mut core_payload_descs: Vec<PayloadDescriptor> = Vec::new();
    let mut core_assets: Vec<FrontendAsset> = Vec::new();
    if let Some(assets) = frontend_assets {
        for (asset_name, &asset_bytes) in assets {
            if asset_name.trim().is_empty() {
                return Err(CrucibleError::InvalidArg(
                    "frontend asset name must be non-empty".to_string(),
                ));
            }
            let pid = sha256_bytes(asset_bytes);
            payload_ids_hex.insert(format!("asset:{asset_name}"), hex::encode(pid));
            if seen_pids.insert(pid) {
                let safe = sanitize_payload_name(asset_name);
                let dir_rel = format!("assets/{safe}.safetensors");
                let packed_name = format!("assets.{safe}");
                unique_payloads.push((pid, dir_rel, packed_name, Cow::Borrowed(asset_bytes)));
            }
            core_payload_descs.push(PayloadDescriptor {
                id: pid.to_vec(),
                nbytes: asset_bytes.len() as u64,
            });
            core_assets.push(FrontendAsset {
                name: asset_name.clone(),
                payload: Some(PayloadUse {
                    slice: Some(PayloadSlice {
                        payload_id: pid.to_vec(),
                        offset: 0,
                        nbytes: asset_bytes.len() as u64,
                    }),
                    role: PayloadRole::Frontend as i32,
                }),
                sha256: pid.to_vec(),
            });
        }
    }
    let asset_count = core_assets.len();

    // Resolve Ed25519 signing key (explicit or ephemeral dev key).
    let (signing_key, ephemeral_dev_key) = match signing_key_hex {
        Some(hex_str) if !hex_str.trim().is_empty() => {
            let raw = hex::decode(hex_str.trim()).map_err(|e| {
                CrucibleError::InvalidArg(format!("invalid signing_key_hex: {e}"))
            })?;
            let arr: [u8; 32] = raw.as_slice().try_into().map_err(|_| {
                CrucibleError::InvalidArg(format!(
                    "signing_key_hex must decode to 32 bytes (got {})",
                    raw.len()
                ))
            })?;
            (SigningKey::from_bytes(&arr), false)
        }
        _ => {
            let mut seed = [0u8; 32];
            fill_os_random(&mut seed)?;
            (SigningKey::from_bytes(&seed), true)
        }
    };
    let verifying_key = signing_key.verifying_key();
    let public_key_hex = hex::encode(verifying_key.to_bytes());
    let signer_fingerprint_hex = hex::encode(key_fingerprint(&verifying_key));

    let publisher_namespace = publisher_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or(meta.publisher_namespace)
        .unwrap_or_else(|| {
            if ephemeral_dev_key {
                "superalloy-dev".to_string()
            } else {
                "superalloy-local".to_string()
            }
        });
    let development_flag = meta.publisher_development.unwrap_or(ephemeral_dev_key);

    // Deterministic 32-byte core_id over contract + deployment + payload IDs.
    let mut id_hasher = Sha256::new();
    id_hasher.update(b"superalloy-core-id-v2");
    id_hasher.update(serving.model_id.as_bytes());
    id_hasher.update(serving.identity.as_bytes());
    id_hasher.update(meta.deployment_id.as_bytes());
    id_hasher.update(&contract_pb);
    for (pid, _, _, _) in &unique_payloads {
        id_hasher.update(pid);
    }
    let core_id: [u8; 32] = id_hasher.finalize().into();

    let rank_body = RankBody {
        rank: meta.rank,
        deployment_id: meta.deployment_id.clone(),
        allocations,
        initializers,
        payloads: rank_payload_descs,
        resources: rank_resources,
    };

    let dep_body = DeploymentBody {
        deployment_id: meta.deployment_id.clone(),
        tensor_parallel: meta.tensor_parallel,
        contract: Some(serving.clone()),
        payloads: vec![],
        ranks: vec![],
    };

    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: core_id.to_vec(),
        model_identity: serving.identity.clone(),
        hardware_identity: meta.hardware_identity,
        publisher: Some(PublisherMetadata {
            namespace: publisher_namespace.clone(),
            official_source: meta.official_source,
            development: development_flag,
            license_name: meta.license_name,
            license_link: meta.license_link,
            ranks: meta.tensor_parallel.max(1),
        }),
        payloads: core_payload_descs,
        assets: core_assets,
        deployments: vec![],
    };

    let protected =
        sign_protected_core(&signing_key, core_body, vec![(dep_body, vec![rank_body])])?;

    let named: Vec<NamedPayload<'_>> = unique_payloads
        .iter()
        .map(|(pid, rel, tname, bytes)| NamedPayload {
            payload_id: *pid,
            directory_rel_path: rel.clone(),
            packed_tensor_name: tname.clone(),
            bytes: bytes.as_ref(),
        })
        .collect();

    let final_path: PathBuf = match form {
        ContainerForm::Directory => {
            write_directory_ingot(
                output_path,
                &protected,
                vec![meta.deployment_id.clone()],
                &named,
            )?;
            output_path.to_path_buf()
        }
        ContainerForm::Packed => {
            let p = if output_path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                output_path.to_path_buf()
            } else {
                output_path.with_extension("safetensors")
            };
            write_packed_ingot(
                &p,
                &protected,
                vec![meta.deployment_id.clone()],
                &named,
            )?;
            p
        }
    };

    Ok(ExportIngotReport {
        output_path: final_path.display().to_string(),
        output_format: match form {
            ContainerForm::Directory => "directory".to_string(),
            ContainerForm::Packed => "packed".to_string(),
        },
        core_id_hex: hex::encode(core_id),
        contract_sha256,
        deployment_id: meta.deployment_id,
        publisher_namespace,
        public_key_hex,
        signer_fingerprint_hex,
        ephemeral_dev_key,
        payload_count: unique_payloads.len(),
        payload_ids: payload_ids_hex,
        has_mtl4_archive,
        archive_raw_nbytes,
        archive_compressed_nbytes,
        archive_chunk_count,
        has_program_bundle,
        program_bundle_raw_nbytes,
        program_bundle_compressed_nbytes,
        program_bundle_chunk_count,
        asset_count,
        alignment_bytes: INGOT_ALIGNMENT,
    })
}

/// Strictly open, validate 16 KiB safetensors alignment, validate `PreparedContract`,
/// verify payload SHA-256 digests and executable resources, and (when `public_key_hex` is
/// supplied) cryptographically verify Ed25519 `ProtectedCore` signatures via `superalloy-ingot`.
pub fn verify_ingot_native(
    ingot_path: &Path,
    public_key_hex: Option<&str>,
) -> Result<Value, CrucibleError> {
    let container = IngotContainer::open(ingot_path)?;

    // Verify 16 KiB alignment explicitly on primary container header.
    let primary_data_start = container.primary().header().data_start;
    if (primary_data_start as usize) % INGOT_ALIGNMENT != 0 {
        return Err(CrucibleError::Contract(format!(
            "primary data_start {primary_data_start} is not {INGOT_ALIGNMENT}-byte aligned"
        )));
    }

    let claim = CoreClaim::read(container.protected_core())?;

    if let Some(pk_hex) = public_key_hex.map(str::trim).filter(|s| !s.is_empty()) {
        let pk_bytes = hex::decode(pk_hex)
            .map_err(|e| CrucibleError::InvalidArg(format!("invalid public_key_hex: {e}")))?;
        let pk_arr: [u8; 32] = pk_bytes.as_slice().try_into().map_err(|_| {
            CrucibleError::InvalidArg(format!(
                "public_key_hex must decode to 32 bytes (got {})",
                pk_bytes.len()
            ))
        })?;
        // Validate curve point early.
        let _ = VerifyingKey::from_bytes(&pk_arr)
            .map_err(|e| CrucibleError::InvalidArg(format!("invalid Ed25519 public key: {e}")))?;

        let mut trust = PublisherTrustStore::new();
        trust.add_profile(PublisherProfile {
            name: claim.namespace.clone(),
            namespace: claim.namespace.clone(),
            public_key: pk_arr,
            development: claim.development,
        })?;

        let verified = VerifiedCore::verify_container(container, &trust)?;
        let report = build_inspect_report(&verified)?;
        let authorized = verified.authorize(&claim.namespace, true)?;

        // Also authenticate and decode every ExecutableResource (e.g., MTL4Archive).
        let mut decoded_executables = Vec::new();
        for dep in authorized.deployments() {
            for rb in &dep.ranks {
                for res in &rb.resources {
                    let decoded = authorized.decode_executable(res)?;
                    decoded_executables.push(json!({
                        "deployment_id": dep.deployment.deployment_id,
                        "rank": rb.rank,
                        "resource_id": res.resource_id,
                        "decoded_nbytes": decoded.len(),
                        "decoded_sha256": hex::encode(sha256_bytes(&decoded)),
                        "chunk_count": res.chunk_sha256.len(),
                    }));
                }
            }
        }

        let mut val = serde_json::to_value(&report)?;
        if let Some(map) = val.as_object_mut() {
            map.insert("signature_verified".to_string(), Value::Bool(true));
            map.insert("alignment_verified".to_string(), Value::Bool(true));
            map.insert("contract_verified".to_string(), Value::Bool(true));
            map.insert("payloads_verified".to_string(), Value::Bool(true));
            map.insert("alignment_bytes".to_string(), json!(INGOT_ALIGNMENT));
            map.insert(
                "decoded_executables".to_string(),
                Value::Array(decoded_executables),
            );
        }
        return Ok(val);
    }

    // Structural + commitment + PreparedContract + payload SHA-256 verification without a trusted key.
    let protected = container.protected_core();
    let core_body = CoreBody::decode(protected.core_body.as_slice())
        .map_err(superalloy_ingot::IngotError::from)?;
    if core_body.format_version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
        return Err(CrucibleError::Contract(format!(
            "unsupported CoreBody.format_version {}",
            core_body.format_version
        )));
    }

    let mut payload_ids_to_check: HashSet<[u8; 32]> = HashSet::new();
    for p in &core_body.payloads {
        let pid: [u8; 32] = p.id.as_slice().try_into().map_err(|_| {
            CrucibleError::Contract("PayloadDescriptor.id must be 32 bytes".to_string())
        })?;
        payload_ids_to_check.insert(pid);
    }

    let mut deployments_json = Vec::new();
    let mut decoded_executables = Vec::new();

    for (dep_pos, signed_dep) in protected.deployments.iter().enumerate() {
        let commit = core_body
            .deployments
            .get(signed_dep.index as usize)
            .ok_or_else(|| {
                CrucibleError::Contract(format!(
                    "SignedDeployment index {} out of bounds",
                    signed_dep.index
                ))
            })?;
        if sha256_bytes(&signed_dep.body).as_slice() != commit.body_digest.as_slice() {
            return Err(CrucibleError::Contract(format!(
                "DeploymentBody `{}` digest mismatch",
                commit.deployment_id
            )));
        }
        let dep_body = DeploymentBody::decode(signed_dep.body.as_slice())
            .map_err(superalloy_ingot::IngotError::from)?;
        let serving = dep_body.contract.as_ref().ok_or_else(|| {
            CrucibleError::Contract(format!(
                "deployment `{}` missing ServingContract",
                dep_body.deployment_id
            ))
        })?;

        let mut ranks_json = Vec::new();
        for signed_rank in protected
            .ranks
            .iter()
            .filter(|r| r.deployment == dep_pos as u32)
        {
            let rank_commit = dep_body
                .ranks
                .iter()
                .find(|rc| rc.rank == signed_rank.rank)
                .ok_or_else(|| {
                    CrucibleError::Contract(format!(
                        "SignedRank {} missing commitment",
                        signed_rank.rank
                    ))
                })?;
            if sha256_bytes(&signed_rank.body).as_slice() != rank_commit.body_digest.as_slice() {
                return Err(CrucibleError::Contract(format!(
                    "RankBody {} digest mismatch",
                    signed_rank.rank
                )));
            }
            let rank_body = RankBody::decode(signed_rank.body.as_slice())
                .map_err(superalloy_ingot::IngotError::from)?;

            let prepared = PreparedContract::new(
                serving.clone(),
                rank_body.allocations.clone(),
                rank_body.initializers.clone(),
            );
            prepared.validate()?;

            for p in &rank_body.payloads {
                let pid: [u8; 32] = p.id.as_slice().try_into().map_err(|_| {
                    CrucibleError::Contract("PayloadDescriptor.id must be 32 bytes".to_string())
                })?;
                let actual_len = container.payload_len(&pid)?;
                if actual_len != p.nbytes {
                    return Err(CrucibleError::Contract(format!(
                        "payload {} length mismatch: container has {actual_len}, expected {}",
                        hex::encode(pid),
                        p.nbytes
                    )));
                }
                payload_ids_to_check.insert(pid);
            }

            for res in &rank_body.resources {
                let slice = res.stored.as_ref().ok_or_else(|| {
                    CrucibleError::Contract("ExecutableResource missing stored slice".to_string())
                })?;
                let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
                    CrucibleError::Contract("ExecutableResource payload_id != 32 B".to_string())
                })?;
                let stored = container.read_payload_slice(&pid, slice.offset, slice.nbytes)?;
                let decoded = verify_and_decode_executable(res, &stored)?;
                decoded_executables.push(json!({
                    "deployment_id": dep_body.deployment_id,
                    "rank": rank_body.rank,
                    "resource_id": res.resource_id,
                    "decoded_nbytes": decoded.len(),
                    "decoded_sha256": hex::encode(sha256_bytes(&decoded)),
                    "chunk_count": res.chunk_sha256.len(),
                }));
            }

            let mut by_class: BTreeMap<String, u64> = BTreeMap::new();
            for alloc in &rank_body.allocations {
                let cname = StorageClass::try_from(alloc.storage_class)
                    .map(|c| format!("{c:?}"))
                    .unwrap_or_else(|_| "Unknown".to_string());
                *by_class.entry(cname).or_insert(0) += alloc.nbytes;
            }
            ranks_json.push(json!({
                "rank": rank_body.rank,
                "allocation_count": rank_body.allocations.len(),
                "initializer_count": rank_body.initializers.len(),
                "executable_resource_count": rank_body.resources.len(),
                "bytes_by_storage_class": by_class,
            }));
        }

        let geo = serving
            .cache_geometry
            .as_ref()
            .expect("validated CacheGeometry");
        let cont = serving
            .continuation
            .as_ref()
            .expect("validated ContinuationLayout");
        let vision = serving.vision.as_ref().expect("validated VisionCapacity");
        let mut program_counts: BTreeMap<String, usize> = BTreeMap::new();
        for g in &serving.graphs {
            let kname = ProgramKind::try_from(g.kind)
                .map(|k| format!("{k:?}"))
                .unwrap_or_else(|_| "Unknown".to_string());
            *program_counts.entry(kname).or_insert(0) += 1;
        }

        deployments_json.push(json!({
            "deployment_id": dep_body.deployment_id,
            "tensor_parallel": dep_body.tensor_parallel,
            "model_id": serving.model_id,
            "identity": serving.identity,
            "execution_abi": serving.execution_abi,
            "model_contract_version": serving.model_contract_version,
            "payload_format_version": serving.payload_format_version,
            "max_active": serving.max_active,
            "max_sequence_tokens": serving.max_sequence_tokens,
            "prefill_chunk_size": serving.prefill_chunk_size,
            "page_tokens": serving.page_tokens,
            "resolved_completion_token_capacity": resolve_completion_token_capacity(serving.completion_token_capacity),
            "vision_enabled": vision.is_vision_enabled(),
            "cache_geometry_fingerprint": hex::encode(cache_geometry_fingerprint(geo)),
            "continuation_row_bytes": cont.row_bytes,
            "state_rows_per_request": cont.state_rows_per_request,
            "program_counts_by_kind": program_counts,
            "speculative": SpeculativeInspect::from_contract(serving.speculative.as_ref()),
            "ranks": ranks_json,
        }));
    }

    for pid in payload_ids_to_check {
        let actual = container.hash_payload(&pid)?;
        if actual != pid {
            return Err(CrucibleError::Contract(format!(
                "payload {} SHA-256 mismatch (tampered bytes)",
                hex::encode(pid)
            )));
        }
    }

    let form_str = match container.form() {
        ContainerForm::Packed => "packed",
        ContainerForm::Directory => "directory",
    };

    Ok(json!({
        "verified": false,
        "signature_verified": false,
        "alignment_verified": true,
        "contract_verified": true,
        "payloads_verified": true,
        "alignment_bytes": INGOT_ALIGNMENT,
        "container_form": form_str,
        "claim": claim,
        "deployments": deployments_json,
        "decoded_executables": decoded_executables,
    }))
}

// ============================================================================
// JSON -> Protobuf contract translation
// ============================================================================

struct ExportMeta {
    deployment_id: String,
    tensor_parallel: u32,
    rank: u32,
    hardware_identity: String,
    publisher_namespace: Option<String>,
    publisher_development: Option<bool>,
    official_source: String,
    license_name: String,
    license_link: String,
}

fn parse_contract_and_rank(
    obj: &serde_json::Map<String, Value>,
    payloads: &BTreeMap<String, &[u8]>,
    name_to_pid: &BTreeMap<String, [u8; 32]>,
) -> Result<(ServingContract, Vec<Allocation>, Vec<Initializer>, ExportMeta), CrucibleError> {
    let model_id = req_str(obj, "model_id")?;
    let identity = req_str(obj, "identity")?;
    let execution_abi = opt_u64(obj, "execution_abi")?.unwrap_or(6) as u32;
    let model_contract_version = opt_u64(obj, "model_contract_version")?.unwrap_or(3) as u32;
    let payload_format_version =
        opt_u64(obj, "payload_format_version")?.unwrap_or(u64::from(SUPPORTED_PAYLOAD_FORMAT_VERSION))
            as u32;

    let max_active = req_u64(obj, "max_active")?;
    let max_sequence_tokens = req_u64(obj, "max_sequence_tokens")?;
    let prefill_chunk_size = req_u64(obj, "prefill_chunk_size")?;
    let page_tokens = req_u64(obj, "page_tokens")?;
    let completion_token_capacity = opt_u64(obj, "completion_token_capacity")?.unwrap_or(0) as u32;
    let reserve_bytes = opt_u64(obj, "reserve_bytes")?;

    let vocab = obj.get("vocab").and_then(Value::as_object).map(parse_vocab).transpose()?;
    let sampling_defaults = obj
        .get("sampling_defaults")
        .and_then(Value::as_object)
        .map(parse_sampling)
        .transpose()?;

    // VisionCapacity: if absent or null, leave None so PreparedContract::validate rejects it!
    let vision = match obj.get("vision") {
        Some(Value::Object(vobj)) => Some(parse_vision(vobj)?),
        Some(Value::Null) | None => None,
        Some(_) => {
            return Err(CrucibleError::Contract(
                "vision field must be an object".to_string(),
            ))
        }
    };

    let frontend = obj
        .get("frontend")
        .and_then(Value::as_object)
        .map(parse_frontend)
        .transpose()?;

    let cache_geometry = obj
        .get("cache_geometry")
        .and_then(Value::as_object)
        .map(parse_cache_geometry)
        .transpose()?;

    let continuation = obj
        .get("continuation")
        .and_then(Value::as_object)
        .map(parse_continuation)
        .transpose()?;

    let embedding_tables = parse_vec_opt(obj, "embedding_tables", parse_embedding_table)?;
    let graphs = parse_vec_opt(obj, "graphs", parse_graph)?;
    let startup_tuning = parse_vec_opt(obj, "startup_tuning", parse_startup_tuning)?;
    let tensors = parse_vec_opt(obj, "tensors", parse_tensor_descriptor)?;
    let core_parameters = parse_vec_opt(obj, "core_parameters", parse_core_parameter)?;
    let speculative = match obj.get("speculative") {
        None | Some(Value::Null) => None,
        Some(Value::Object(sobj)) => Some(parse_speculative(sobj)?),
        Some(Value::String(method)) => Some(SpeculativeContract {
            method: method.clone(),
            draft_tokens: 0,
            ring_entries: 0,
            target_layer_ids: Vec::new(),
            ple_storage: "none".to_string(),
            valid_vocabulary: 0,
        }),
        Some(_) => {
            return Err(CrucibleError::Contract(
                "speculative field must be a JSON object or method string".to_string(),
            ));
        }
    };

    // Parse allocations (if supplied) or synthesize canonical allocations from payloads + cache geometry.
    let mut allocations = Vec::new();
    let mut alloc_payload_map: HashMap<u32, String> = HashMap::new();
    if let Some(arr) = obj.get("allocations").and_then(Value::as_array) {
        for item in arr {
            let aobj = item.as_object().ok_or_else(|| {
                CrucibleError::Contract("allocation entry must be a JSON object".to_string())
            })?;
            let (alloc, payload_hint) = parse_allocation(aobj)?;
            if let Some(pname) = payload_hint {
                alloc_payload_map.insert(alloc.id, pname);
            }
            allocations.push(alloc);
        }
    } else {
        let mut next_id = 1u32;
        for (name, bytes) in payloads {
            allocations.push(Allocation {
                id: next_id,
                name: name.clone(),
                storage_class: StorageClass::PersistentWeights as i32,
                nbytes: (bytes.len() as u64).max(16_384),
                alignment: INGOT_ALIGNMENT as u64,
                sizing: None,
                relocations: vec![],
            });
            alloc_payload_map.insert(next_id, name.clone());
            next_id += 1;
        }
        if let Some(cont) = &continuation {
            allocations.push(Allocation {
                id: next_id,
                name: cache_geometry
                    .as_ref()
                    .map(|g| g.row_plane_name.clone())
                    .unwrap_or_else(|| "continuation.rows".to_string()),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 0,
                alignment: 256,
                sizing: Some(DynamicSizing {
                    group: DynamicCapacityGroup::StateRows as i32,
                    unit_bytes: cont.row_bytes,
                    maximum: 0,
                }),
                relocations: vec![],
            });
            next_id += 1;
        }
        if let Some(cg) = &cache_geometry {
            for plane in &cg.planes {
                allocations.push(Allocation {
                    id: next_id,
                    name: plane.name.clone(),
                    storage_class: StorageClass::RetainedStorage as i32,
                    nbytes: 0,
                    alignment: INGOT_ALIGNMENT as u64,
                    sizing: Some(DynamicSizing {
                        group: DynamicCapacityGroup::KvPages as i32,
                        unit_bytes: plane.unit_bytes,
                        maximum: 0,
                    }),
                    relocations: vec![],
                });
                next_id += 1;
            }
        }
    }

    // Parse explicit initializers, or auto-generate from matching PersistentWeights payloads.
    let initializers = if let Some(arr) = obj.get("initializers").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let iobj = item.as_object().ok_or_else(|| {
                CrucibleError::Contract("initializer entry must be a JSON object".to_string())
            })?;
            out.push(parse_initializer(iobj, name_to_pid)?);
        }
        out
    } else {
        let mut out = Vec::new();
        for alloc in &allocations {
            if alloc.sizing.is_some() {
                continue;
            }
            if StorageClass::try_from(alloc.storage_class) != Ok(StorageClass::PersistentWeights) {
                continue;
            }
            let key = alloc_payload_map
                .get(&alloc.id)
                .map(String::as_str)
                .unwrap_or(alloc.name.as_str());
            if let (Some(pid), Some(raw)) = (name_to_pid.get(key), payloads.get(key)) {
                let copy_len = (raw.len() as u64).min(alloc.nbytes);
                if copy_len > 0 {
                    out.push(Initializer {
                        allocation_id: alloc.id,
                        destination_offset: 0,
                        source: Some(PayloadUse {
                            slice: Some(PayloadSlice {
                                payload_id: pid.to_vec(),
                                offset: 0,
                                nbytes: copy_len,
                            }),
                            role: PayloadRole::Weights as i32,
                        }),
                    });
                }
            }
        }
        out
    };

    let rebuild_hw = obj
        .get("rebuild_manifest")
        .and_then(Value::as_object)
        .and_then(|m| m.get("hardware_identity"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let hardware_identity = opt_str(obj, "hardware_identity")
        .or(rebuild_hw)
        .unwrap_or_else(|| "apple10-metal4".to_string());
    let tensor_parallel = opt_u64(obj, "tensor_parallel")?.unwrap_or(1) as u32;
    let rank = opt_u64(obj, "rank")?.unwrap_or(0) as u32;
    let deployment_id = opt_str(obj, "deployment_id")
        .unwrap_or_else(|| format!("{hardware_identity}-tp{tensor_parallel}"));

    let pub_obj = obj.get("publisher").and_then(Value::as_object);
    let meta = ExportMeta {
        deployment_id,
        tensor_parallel,
        rank,
        hardware_identity,
        publisher_namespace: pub_obj.and_then(|p| opt_str(p, "namespace")),
        publisher_development: pub_obj
            .and_then(|p| p.get("development"))
            .and_then(Value::as_bool),
        official_source: pub_obj
            .and_then(|p| opt_str(p, "official_source"))
            .unwrap_or_default(),
        license_name: pub_obj
            .and_then(|p| opt_str(p, "license_name"))
            .unwrap_or_else(|| "Apache-2.0".to_string()),
        license_link: pub_obj
            .and_then(|p| opt_str(p, "license_link"))
            .unwrap_or_default(),
    };

    let serving = ServingContract {
        model_id,
        identity,
        execution_abi,
        model_contract_version,
        payload_format_version,
        vocab,
        sampling_defaults,
        vision,
        frontend,
        cache_geometry,
        continuation,
        max_active,
        max_sequence_tokens,
        prefill_chunk_size,
        page_tokens,
        completion_token_capacity,
        reserve_bytes,
        embedding_tables,
        graphs,
        startup_tuning,
        tensors,
        core_parameters,
        speculative,
    };

    Ok((serving, allocations, initializers, meta))
}

fn sanitize_payload_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('.');
    let safe = if trimmed.is_empty() || trimmed.starts_with("align.") {
        format!("blob_{trimmed}")
    } else {
        trimmed.to_string()
    };
    safe.replace("..", "_")
}

fn req_str(obj: &serde_json::Map<String, Value>, key: &str) -> Result<String, CrucibleError> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .ok_or_else(|| CrucibleError::Contract(format!("missing string field `{key}`")))
}

fn opt_str(obj: &serde_json::Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(ToString::to_string)
}

fn req_u64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<u64, CrucibleError> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| CrucibleError::Contract(format!("missing uint field `{key}`")))
}

fn opt_u64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<u64>, CrucibleError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| CrucibleError::Contract(format!("field `{key}` must be uint"))),
    }
}

fn opt_i64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<i64>, CrucibleError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| CrucibleError::Contract(format!("field `{key}` must be int"))),
    }
}

fn opt_f32(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<f32>, CrucibleError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(|x| Some(x as f32))
            .ok_or_else(|| CrucibleError::Contract(format!("field `{key}` must be float"))),
    }
}

fn parse_u32_vec(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Vec<u32>, CrucibleError> {
    let Some(arr) = obj.get(key).and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .map(|v| {
            v.as_u64()
                .map(|n| n as u32)
                .ok_or_else(|| CrucibleError::Contract(format!("`{key}` element must be uint")))
        })
        .collect()
}

fn parse_u64_vec(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Vec<u64>, CrucibleError> {
    let Some(arr) = obj.get(key).and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| CrucibleError::Contract(format!("`{key}` element must be uint")))
        })
        .collect()
}

fn parse_str_vec(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Vec<String>, CrucibleError> {
    let Some(arr) = obj.get(key).and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .map(|v| {
            v.as_str()
                .map(ToString::to_string)
                .ok_or_else(|| CrucibleError::Contract(format!("`{key}` element must be string")))
        })
        .collect()
}

fn parse_vec_opt<T>(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    f: impl Fn(&serde_json::Map<String, Value>) -> Result<T, CrucibleError>,
) -> Result<Vec<T>, CrucibleError> {
    let Some(arr) = obj.get(key).and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .map(|v| {
            let m = v.as_object().ok_or_else(|| {
                CrucibleError::Contract(format!("`{key}` element must be JSON object"))
            })?;
            f(m)
        })
        .collect()
}

fn parse_vocab(obj: &serde_json::Map<String, Value>) -> Result<VocabContract, CrucibleError> {
    Ok(VocabContract {
        vocabulary: req_u64(obj, "vocabulary")?,
        input_vocabulary: req_u64(obj, "input_vocabulary")?,
        eos_token_ids: parse_u32_vec(obj, "eos_token_ids")?,
        rejected_tokens: parse_u32_vec(obj, "rejected_tokens")?,
    })
}

fn parse_float_range(
    obj: &serde_json::Map<String, Value>,
) -> Result<SamplingFloatRange, CrucibleError> {
    Ok(SamplingFloatRange {
        min: opt_f32(obj, "min")?,
        max: opt_f32(obj, "max")?,
    })
}

fn parse_int_range(obj: &serde_json::Map<String, Value>) -> Result<SamplingIntRange, CrucibleError> {
    Ok(SamplingIntRange {
        min: opt_i64(obj, "min")?.map(|x| x as i32),
        max: opt_i64(obj, "max")?.map(|x| x as i32),
    })
}

fn parse_sampling(
    obj: &serde_json::Map<String, Value>,
) -> Result<DefaultSamplingParameters, CrucibleError> {
    let mut ranges = if let Some(robj) = obj.get("ranges").and_then(Value::as_object) {
        Some(SamplingRanges {
            temperature: robj
                .get("temperature")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            top_k: robj
                .get("top_k")
                .and_then(Value::as_object)
                .map(parse_int_range)
                .transpose()?,
            top_p: robj
                .get("top_p")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            min_p: robj
                .get("min_p")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            repetition_penalty: robj
                .get("repetition_penalty")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            presence_penalty: robj
                .get("presence_penalty")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            frequency_penalty: robj
                .get("frequency_penalty")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
        })
    } else {
        None
    };

    if ranges.is_none() {
        if let Some(tb) = obj.get("temperature_bounds").and_then(Value::as_object) {
            ranges = Some(SamplingRanges {
                temperature: Some(parse_float_range(tb)?),
                top_k: None,
                top_p: None,
                min_p: None,
                repetition_penalty: None,
                presence_penalty: None,
                frequency_penalty: None,
            });
        }
    }

    Ok(DefaultSamplingParameters {
        seed: opt_u64(obj, "seed")?,
        temperature: opt_f32(obj, "temperature")?.unwrap_or(0.0),
        top_k: opt_i64(obj, "top_k")?.unwrap_or(0) as i32,
        top_p: opt_f32(obj, "top_p")?.unwrap_or(1.0),
        min_p: opt_f32(obj, "min_p")?.unwrap_or(0.0),
        repetition_penalty: opt_f32(obj, "repetition_penalty")?.unwrap_or(1.0),
        presence_penalty: opt_f32(obj, "presence_penalty")?.unwrap_or(0.0),
        frequency_penalty: opt_f32(obj, "frequency_penalty")?.unwrap_or(0.0),
        ranges,
    })
}

fn parse_vision(obj: &serde_json::Map<String, Value>) -> Result<VisionCapacity, CrucibleError> {
    Ok(VisionCapacity {
        feature_slots: opt_u64(obj, "feature_slots")?.unwrap_or(0),
        features_per_request: opt_u64(obj, "features_per_request")?.unwrap_or(0),
        max_images: opt_u64(obj, "max_images")?
            .or(opt_u64(obj, "max_images_per_request")?)
            .unwrap_or(0),
        patches_per_feature: opt_u64(obj, "patches_per_feature")?.unwrap_or(0),
        patch_capacities: parse_u64_vec(obj, "patch_capacities")?,
    })
}

fn parse_tool_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "unspecified" => ToolParserKind::Unspecified,
            "xml_function_call" => ToolParserKind::XmlFunctionCall,
            "argument_tags" => ToolParserKind::ArgumentTags,
            "dsml" => ToolParserKind::Dsml,
            "xtml" => ToolParserKind::Xtml,
            "minimax_xml" => ToolParserKind::MinimaxXml,
            "call_block" => ToolParserKind::CallBlock,
            "atem" => ToolParserKind::Atem,
            "tml_json" => ToolParserKind::TmlJson,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ToolParserKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract("invalid ToolParserKind".to_string()))
}

fn parse_reasoning_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "unspecified" => ReasoningParserKind::Unspecified,
            "think_tags" => ReasoningParserKind::ThinkTags,
            "xtml_think" => ReasoningParserKind::XtmlThink,
            "mm_think" => ReasoningParserKind::MmThink,
            "channel_thought" => ReasoningParserKind::ChannelThought,
            "recipient_headers" => ReasoningParserKind::RecipientHeaders,
            "content_headers" => ReasoningParserKind::ContentHeaders,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ReasoningParserKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract(
        "invalid ReasoningParserKind".to_string(),
    ))
}

fn parse_image_preprocessor_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "unspecified" => ImagePreprocessorKind::Unspecified,
            "standard_rgb_resize" => ImagePreprocessorKind::StandardRgbResize,
            "dynamic_patch_grid" => ImagePreprocessorKind::DynamicPatchGrid,
            "row_major_grid" => ImagePreprocessorKind::RowMajorGrid,
            "patch_merge" => ImagePreprocessorKind::PatchMerge,
            "padded_grid" => ImagePreprocessorKind::PaddedGrid,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ImagePreprocessorKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract(
        "invalid ImagePreprocessorKind".to_string(),
    ))
}

fn parse_image_layout_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "unspecified" => ImageLayoutKind::Unspecified,
            "patch_flat_nhwc" => ImageLayoutKind::PatchFlatNhwc,
            "merged_spatial_2x2" => ImageLayoutKind::MergedSpatial2x2,
            "bracketed_tokens" => ImageLayoutKind::BracketedTokens,
            "class_token" => ImageLayoutKind::ClassToken,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ImageLayoutKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract(
        "invalid ImageLayoutKind".to_string(),
    ))
}

fn parse_frontend(obj: &serde_json::Map<String, Value>) -> Result<FrontendContract, CrucibleError> {
    let tools = match obj.get("tools") {
        Some(Value::Object(t)) => Some(ToolParser {
            kind: t
                .get("kind")
                .map(parse_tool_kind)
                .transpose()?
                .unwrap_or(0),
            wrapping_newlines: opt_u64(t, "wrapping_newlines")?.unwrap_or(0) as u32,
            tag_separator: opt_str(t, "tag_separator").unwrap_or_default(),
        }),
        _ => None,
    };
    let reasoning = match obj.get("reasoning") {
        Some(Value::Object(r)) => Some(ReasoningParser {
            kind: r
                .get("kind")
                .map(parse_reasoning_kind)
                .transpose()?
                .unwrap_or(0),
            open: opt_str(r, "open")
                .or_else(|| opt_str(r, "open_tag"))
                .unwrap_or_default(),
            close: opt_str(r, "close")
                .or_else(|| opt_str(r, "close_tag"))
                .unwrap_or_default(),
            wrapping_newlines: opt_u64(r, "wrapping_newlines")?.unwrap_or(0) as u32,
            terminal_markers: parse_str_vec(r, "terminal_markers")?,
        }),
        _ => None,
    };
    let image_preprocessor = match obj.get("image_preprocessor") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_image_preprocessor_kind(v)?),
    };
    let image_layout = match obj.get("image_layout") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_image_layout_kind(v)?),
    };
    Ok(FrontendContract {
        tools,
        reasoning,
        image_preprocessor,
        image_layout,
        position_dimensions: opt_u64(obj, "position_dimensions")?.unwrap_or(1) as u32,
        assistant_marker: opt_str(obj, "assistant_marker").unwrap_or_default(),
        message_end_markers: parse_str_vec(obj, "message_end_markers")?,
    })
}

fn parse_cache_geometry(
    obj: &serde_json::Map<String, Value>,
) -> Result<CacheGeometry, CrucibleError> {
    let planes = parse_vec_opt(obj, "planes", |p| {
        Ok(PagePlane {
            name: req_str(p, "name")?,
            unit_bytes: req_u64(p, "unit_bytes")?,
        })
    })?;
    Ok(CacheGeometry {
        page_tokens: req_u64(obj, "page_tokens")?,
        planes,
        row_plane_name: req_str(obj, "row_plane_name")?,
        row_bytes: req_u64(obj, "row_bytes")?,
    })
}

fn parse_continuation(
    obj: &serde_json::Map<String, Value>,
) -> Result<ContinuationLayout, CrucibleError> {
    let regions = parse_vec_opt(obj, "regions", |r| {
        Ok(StateRegion {
            name: req_str(r, "name")?,
            offset_bytes: req_u64(r, "offset_bytes")?,
            size_bytes: req_u64(r, "size_bytes")?,
        })
    })?;
    Ok(ContinuationLayout {
        row_bytes: req_u64(obj, "row_bytes")?,
        regions,
        state_rows_per_request: opt_u64(obj, "state_rows_per_request")?.unwrap_or(1),
    })
}

fn parse_embedding_table(
    obj: &serde_json::Map<String, Value>,
) -> Result<EmbeddingTableDesc, CrucibleError> {
    Ok(EmbeddingTableDesc {
        id: req_u64(obj, "id")? as u32,
        name: req_str(obj, "name")?,
        rows: req_u64(obj, "rows")?,
        embedding_width: req_u64(obj, "embedding_width")? as u32,
        scale_block: opt_u64(obj, "scale_block")?.unwrap_or(0) as u32,
    })
}

fn parse_program_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "init" => ProgramKind::Init,
            "restore" => ProgramKind::Restore,
            "snapshot" => ProgramKind::Snapshot,
            "prefill" => ProgramKind::Prefill,
            "terminal_prefill" => ProgramKind::TerminalPrefill,
            "scored_prefill" => ProgramKind::ScoredPrefill,
            "decode" => ProgramKind::Decode,
            "speculative" => ProgramKind::Speculative,
            "mixed" => ProgramKind::Mixed,
            "resume" => ProgramKind::Resume,
            "vision" => ProgramKind::Vision,
            "startup_tuning" => ProgramKind::StartupTuning,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ProgramKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract("invalid ProgramKind".to_string()))
}

fn parse_arg_binding(obj: &serde_json::Map<String, Value>) -> Result<ArgBinding, CrucibleError> {
    let slot = req_u64(obj, "slot")? as u32;
    let target = if let Some(bo) = obj.get("buffer_offset").and_then(Value::as_object) {
        Some(ArgBindingTarget::BufferOffset(AllocationOffset {
            allocation_id: req_u64(bo, "allocation_id")? as u32,
            byte_offset: opt_u64(bo, "byte_offset")?.unwrap_or(0),
        }))
    } else if let Some(tid) = opt_u64(obj, "tensor_desc_id")? {
        Some(ArgBindingTarget::TensorDescId(tid as u32))
    } else if let Some(aid) = opt_u64(obj, "allocation_id")? {
        Some(ArgBindingTarget::BufferOffset(AllocationOffset {
            allocation_id: aid as u32,
            byte_offset: opt_u64(obj, "byte_offset")?.unwrap_or(0),
        }))
    } else {
        None
    };
    Ok(ArgBinding { slot, target })
}

fn parse_value_source(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let norm = s.trim().to_ascii_lowercase();
        let stripped = norm.strip_prefix("value_source_").unwrap_or(&norm);
        let src = match stripped {
            "unspecified" => ValueSource::Unspecified,
            "constant" => ValueSource::Constant,
            "request_slot" => ValueSource::RequestSlot,
            "request_generation" => ValueSource::RequestGeneration,
            "live_rows" => ValueSource::LiveRows,
            "query_length" => ValueSource::QueryLength,
            "sample_enabled" => ValueSource::SampleEnabled,
            "prompt_token" => ValueSource::PromptToken,
            "pending_token" => ValueSource::PendingToken,
            "prompt_position" => ValueSource::PromptPosition,
            "page_table" => ValueSource::PageTable,
            "live_state_rows" => ValueSource::LiveStateRows,
            "prefix_state_row" => ValueSource::PrefixStateRow,
            "snapshot_state_row" => ValueSource::SnapshotStateRow,
            "consumed_tokens" => ValueSource::ConsumedTokens,
            "prefill_row" => ValueSource::PrefillRow,
            "sampling_seed" => ValueSource::SamplingSeed,
            "sampling_parameters" => ValueSource::SamplingParameters,
            "grammar_mask" => ValueSource::GrammarMask,
            "speculative_prefix_limit" => ValueSource::SpeculativePrefixLimit,
            "image_tensor" => ValueSource::ImageTensor,
            "frame_index" => ValueSource::FrameIndex,
            "submission_sequence" => ValueSource::SubmissionSequence,
            "core_parameter" => ValueSource::CoreParameter,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ValueSource `{other}`"
                )))
            }
        };
        return Ok(src as i32);
    }
    Err(CrucibleError::Contract("invalid ValueSource".to_string()))
}

fn parse_input_indexing(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let norm = s.trim().to_ascii_lowercase();
        let stripped = norm.strip_prefix("input_indexing_").unwrap_or(&norm);
        let idx = match stripped {
            "unspecified" => InputIndexing::Unspecified,
            "scalar" => InputIndexing::Scalar,
            "submission_row" => InputIndexing::SubmissionRow,
            "request_row" => InputIndexing::RequestRow,
            "packed_token" => InputIndexing::PackedToken,
            "active_row" => InputIndexing::ActiveRow,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown InputIndexing `{other}`"
                )))
            }
        };
        return Ok(idx as i32);
    }
    Err(CrucibleError::Contract("invalid InputIndexing".to_string()))
}

fn parse_core_parameter(
    obj: &serde_json::Map<String, Value>,
) -> Result<CoreParameterSpec, CrucibleError> {
    let name = req_str(obj, "name")?;
    let default_value = opt_f32(obj, "default_value")?.unwrap_or(0.0);
    let min_value = opt_f32(obj, "min_value")?.unwrap_or(0.0);
    let max_value = opt_f32(obj, "max_value")?.unwrap_or(1.0);
    let affects_prefix_cache = match obj.get("affects_prefix_cache") {
        None | Some(Value::Null) => false,
        Some(v) => v.as_bool().ok_or_else(|| {
            CrucibleError::Contract("field `affects_prefix_cache` must be bool".to_string())
        })?,
    };
    let parameter_index = opt_u64(obj, "parameter_index")?.unwrap_or(0) as u32;
    Ok(CoreParameterSpec {
        name,
        default_value,
        min_value,
        max_value,
        affects_prefix_cache,
        parameter_index,
    })
}

fn parse_speculative(
    obj: &serde_json::Map<String, Value>,
) -> Result<SpeculativeContract, CrucibleError> {
    let method = opt_str(obj, "method").unwrap_or_else(|| "none".to_string());
    let draft_tokens = opt_u64(obj, "draft_tokens")?.unwrap_or(0) as u32;
    let ring_entries = opt_u64(obj, "ring_entries")?.unwrap_or(0) as u32;
    let target_layer_ids = parse_u32_vec(obj, "target_layer_ids")?;
    let ple_storage = opt_str(obj, "ple_storage").unwrap_or_else(|| "none".to_string());
    let valid_vocabulary = opt_u64(obj, "valid_vocabulary")?.unwrap_or(0) as u32;
    Ok(SpeculativeContract {
        method,
        draft_tokens,
        ring_entries,
        target_layer_ids,
        ple_storage,
        valid_vocabulary,
    })
}

fn parse_graph(obj: &serde_json::Map<String, Value>) -> Result<GraphContract, CrucibleError> {
    let kind = obj
        .get("kind")
        .ok_or_else(|| CrucibleError::Contract("graph missing `kind`".to_string()))
        .and_then(parse_program_kind)?;

    let inputs = parse_vec_opt(obj, "inputs", |i| {
        let source = match i.get("source") {
            None | Some(Value::Null) => ValueSource::Unspecified as i32,
            Some(v) => parse_value_source(v)?,
        };
        let indexing = match i.get("indexing") {
            None | Some(Value::Null) => InputIndexing::Unspecified as i32,
            Some(v) => parse_input_indexing(v)?,
        };
        Ok(ValueBinding {
            allocation_id: req_u64(i, "allocation_id")? as u32,
            byte_offset: opt_u64(i, "byte_offset")?.unwrap_or(0),
            source,
            indexing,
            value_offset: opt_i64(i, "value_offset")?.unwrap_or(0),
            padding: opt_i64(i, "padding")?.unwrap_or(0),
            core_parameter_index: opt_u64(i, "core_parameter_index")?.unwrap_or(0) as u32,
        })
    })?;

    let state_key = if obj.contains_key("state") {
        "state"
    } else {
        "state_accesses"
    };
    let state = parse_vec_opt(obj, state_key, |s| {
        Ok(StateAccess {
            allocation_id: req_u64(s, "allocation_id")? as u32,
            offset_bytes: opt_u64(s, "offset_bytes")?.unwrap_or(0),
            stride_bytes: opt_u64(s, "stride_bytes")?.unwrap_or(0),
            nbytes: opt_u64(s, "nbytes")?.unwrap_or(0),
            access: opt_i64(s, "access")?.unwrap_or(StateAccessKind::Unspecified as i64) as i32,
        })
    })?;

    let draft_cursor = obj
        .get("draft_cursor")
        .and_then(Value::as_object)
        .map(|dc| {
            Ok::<_, CrucibleError>(CompletionCursor {
                allocation_id: req_u64(dc, "allocation_id")? as u32,
                offset_bytes: opt_u64(dc, "offset_bytes")?.unwrap_or(0),
                lag_tokens: opt_u64(dc, "lag_tokens")?.unwrap_or(0),
            })
        })
        .transpose()?;

    let tuned_bindings = parse_vec_opt(obj, "tuned_bindings", |tb| {
        Ok(TunedBinding {
            allocation_id: req_u64(tb, "allocation_id")? as u32,
            tuning_program: req_str(tb, "tuning_program")?,
        })
    })?;

    let mut arg_bindings = parse_vec_opt(obj, "arg_bindings", parse_arg_binding)?;
    if arg_bindings.is_empty() {
        if let Some(first_op) = obj
            .get("ops")
            .and_then(Value::as_array)
            .and_then(|ops| ops.first())
            .and_then(Value::as_object)
        {
            arg_bindings = parse_vec_opt(first_op, "bindings", parse_arg_binding)?;
        }
    }

    Ok(GraphContract {
        name: req_str(obj, "name")?,
        kind,
        batch_capacity: opt_u64(obj, "batch_capacity")?.unwrap_or(1),
        token_capacity: opt_u64(obj, "token_capacity")?.unwrap_or(0),
        prefill_capacity: opt_u64(obj, "prefill_capacity")?.unwrap_or(0),
        draft_tokens: opt_u64(obj, "draft_tokens")?.map(|v| v as u32),
        verify_tokens: opt_u64(obj, "verify_tokens")?.map(|v| v as u32),
        packed_token_capacity: opt_u64(obj, "packed_token_capacity")?.unwrap_or(0),
        state_rows_per_request: opt_u64(obj, "state_rows_per_request")?.unwrap_or(1),
        inputs,
        state,
        draft_cursor,
        embedding_tables: parse_u32_vec(obj, "embedding_tables")?,
        tuned_bindings,
        arg_bindings,
    })
}

fn parse_startup_tuning(
    obj: &serde_json::Map<String, Value>,
) -> Result<StartupTuningProgram, CrucibleError> {
    Ok(StartupTuningProgram {
        name: req_str(obj, "name")?,
        output_allocations: parse_u32_vec(obj, "output_allocations")?,
        status_allocation_id: req_u64(obj, "status_allocation_id")? as u32,
        status_offset: opt_u64(obj, "status_offset")?.unwrap_or(0),
    })
}

fn parse_tensor_dtype(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let d = match s.trim().to_ascii_lowercase().as_str() {
            "bf16" => TensorDType::Bf16,
            "fp16" | "f16" => TensorDType::Fp16,
            "fp32" | "f32" => TensorDType::Fp32,
            "fp8_e4m3" => TensorDType::Fp8E4m3,
            "fp4_e2m1" => TensorDType::Fp4E2m1,
            "int8" | "i8" => TensorDType::Int8,
            "int4" => TensorDType::Int4,
            "int2" => TensorDType::Int2,
            "ue8m0" => TensorDType::Ue8m0,
            "int32" | "i32" => TensorDType::Int32,
            "int64" | "i64" => TensorDType::Int64,
            "uint32" | "u32" => TensorDType::Uint32,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown TensorDType `{other}`"
                )))
            }
        };
        return Ok(d as i32);
    }
    Err(CrucibleError::Contract("invalid TensorDType".to_string()))
}

fn parse_tensor_descriptor(
    obj: &serde_json::Map<String, Value>,
) -> Result<TensorDescriptor, CrucibleError> {
    let dimensions = parse_u64_vec(obj, "dimensions")?;
    let strides = parse_u64_vec(obj, "strides")?;
    let rank = opt_u64(obj, "rank")?.unwrap_or(dimensions.len() as u64) as u32;
    let dtype = obj
        .get("dtype")
        .ok_or_else(|| CrucibleError::Contract("tensor descriptor missing dtype".to_string()))
        .and_then(parse_tensor_dtype)?;
    let scale_plane = obj
        .get("scale_plane")
        .and_then(Value::as_object)
        .map(|sp| {
            Ok::<_, CrucibleError>(ScalePlaneDescriptor {
                scale_allocation_id: req_u64(sp, "scale_allocation_id")? as u32,
                scale_byte_offset: opt_u64(sp, "scale_byte_offset")?.unwrap_or(0),
                scale_row_stride_bytes: req_u64(sp, "scale_row_stride_bytes")?,
                block_size: opt_u64(sp, "block_size")?.unwrap_or(32) as u32,
            })
        })
        .transpose()?;
    Ok(TensorDescriptor {
        id: req_u64(obj, "id")? as u32,
        name: req_str(obj, "name")?,
        dtype,
        rank,
        dimensions,
        strides,
        data_allocation_id: req_u64(obj, "data_allocation_id")? as u32,
        data_byte_offset: opt_u64(obj, "data_byte_offset")?.unwrap_or(0),
        scale_plane,
    })
}

fn parse_storage_class(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let c = match s.trim().to_ascii_lowercase().as_str() {
            "persistent_weights" => StorageClass::PersistentWeights,
            "retained_storage" => StorageClass::RetainedStorage,
            "scratch_arena" => StorageClass::ScratchArena,
            "transient" => StorageClass::Transient,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown StorageClass `{other}`"
                )))
            }
        };
        return Ok(c as i32);
    }
    Err(CrucibleError::Contract("invalid StorageClass".to_string()))
}

fn parse_dynamic_group(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let g = match s.trim().to_ascii_lowercase().as_str() {
            "state_rows" => DynamicCapacityGroup::StateRows,
            "kv_pages" => DynamicCapacityGroup::KvPages,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown DynamicCapacityGroup `{other}`"
                )))
            }
        };
        return Ok(g as i32);
    }
    Err(CrucibleError::Contract(
        "invalid DynamicCapacityGroup".to_string(),
    ))
}

fn parse_allocation(
    obj: &serde_json::Map<String, Value>,
) -> Result<(Allocation, Option<String>), CrucibleError> {
    let storage_class = obj
        .get("storage_class")
        .ok_or_else(|| CrucibleError::Contract("allocation missing storage_class".to_string()))
        .and_then(parse_storage_class)?;
    let alignment = opt_u64(obj, "alignment")?.unwrap_or(256);
    let sizing = obj
        .get("sizing")
        .and_then(Value::as_object)
        .map(|s| {
            let group = s
                .get("group")
                .ok_or_else(|| CrucibleError::Contract("sizing missing group".to_string()))
                .and_then(parse_dynamic_group)?;
            Ok::<_, CrucibleError>(DynamicSizing {
                group,
                unit_bytes: req_u64(s, "unit_bytes")?,
                maximum: opt_u64(s, "maximum")?.unwrap_or(0),
            })
        })
        .transpose()?;
    let mut nbytes = opt_u64(obj, "nbytes")?.unwrap_or(0);
    if sizing.is_none()
        && nbytes == 0
        && StorageClass::try_from(storage_class) == Ok(StorageClass::ScratchArena)
    {
        nbytes = alignment.max(256);
    }
    let relocations = parse_vec_opt(obj, "relocations", |r| {
        let kind = match r.get("kind") {
            Some(v) if v.is_i64() => v.as_i64().unwrap() as i32,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "gpu_address_64" => RelocationKind::GpuAddress64 as i32,
                "tensor_resource_id_64" => RelocationKind::TensorResourceId64 as i32,
                other => {
                    return Err(CrucibleError::Contract(format!(
                        "unknown RelocationKind `{other}`"
                    )))
                }
            },
            _ => RelocationKind::GpuAddress64 as i32,
        };
        Ok(TypedRelocation {
            offset: req_u64(r, "offset")?,
            target_allocation_id: req_u64(r, "target_allocation_id")? as u32,
            target_offset: opt_u64(r, "target_offset")?.unwrap_or(0),
            kind,
        })
    })?;

    let payload_hint = opt_str(obj, "payload_name");
    let alloc = Allocation {
        id: req_u64(obj, "id")? as u32,
        name: req_str(obj, "name")?,
        storage_class,
        nbytes,
        alignment,
        sizing,
        relocations,
    };
    Ok((alloc, payload_hint))
}

fn parse_initializer(
    obj: &serde_json::Map<String, Value>,
    name_to_pid: &BTreeMap<String, [u8; 32]>,
) -> Result<Initializer, CrucibleError> {
    let payload_id = if let Some(hex_id) = opt_str(obj, "payload_id_hex") {
        let raw = hex::decode(&hex_id)
            .map_err(|e| CrucibleError::Contract(format!("invalid payload_id_hex: {e}")))?;
        if raw.len() != 32 {
            return Err(CrucibleError::Contract(
                "payload_id_hex must decode to 32 bytes".to_string(),
            ));
        }
        raw
    } else if let Some(pname) = opt_str(obj, "payload_name") {
        name_to_pid
            .get(&pname)
            .ok_or_else(|| {
                CrucibleError::Contract(format!("initializer references unknown payload `{pname}`"))
            })?
            .to_vec()
    } else {
        return Err(CrucibleError::Contract(
            "initializer requires `payload_name` or `payload_id_hex`".to_string(),
        ));
    };
    let role = opt_i64(obj, "role")?.unwrap_or(PayloadRole::Weights as i64) as i32;
    Ok(Initializer {
        allocation_id: req_u64(obj, "allocation_id")? as u32,
        destination_offset: opt_u64(obj, "destination_offset")?.unwrap_or(0),
        source: Some(PayloadUse {
            slice: Some(PayloadSlice {
                payload_id,
                offset: opt_u64(obj, "offset")?.unwrap_or(0),
                nbytes: req_u64(obj, "nbytes")?,
            }),
            role,
        }),
    })
}
