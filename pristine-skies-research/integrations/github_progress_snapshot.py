"""Build an allowlisted, read-only snapshot of local airfoil research progress."""

from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time


CODE_ROOT = "outputs/Pristine_Skies_Research"
CODE_PREFIX = f"engineering/current/{CODE_ROOT}"
PREFIX = "updates/continuous-airfoil"
WORK = "work/airfoil_tandem"
POINT_FIELDS = ("target_cl", "status", "actual_cl", "cl_error", "alpha_deg", "cdiw", "cmy",
                "cdiw_delta", "cdiw_ratio", "cmy_delta")
REPLAY_FILES = ("acquire.vspscript", "console.log", "point.history", "point.polar",
                "point.vkey", "point.vspaero", "point.vspgeom", "section.dat", "wing.vsp3")
PUBLISHED_REPLAY_FILES = ("point.history", "point.polar", "point.vspaero", "point.vspgeom",
                          "section.dat", "wing.vsp3")
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")
HEX_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
HOME_PATH = re.compile(r"(?i)(?:[a-z]:[\\/]+(?:users|documents and settings)[\\/]+|/home/)[^\s\"'<>]+")
CODE_FILES = (
    "README.md", "run.py", "Run-AirfoilSearch.ps1", "Run-AirfoilShapeSearch.ps1", "Run-GitHubProgress.ps1",
    "Run-WindAIFieldAcquisition.ps1",
    "Run-ViscousAirfoilResearch.ps1", "Run-WingSearch.ps1", "Run-SeagateMaintenance.ps1",
    "Run-SeagateOffload.ps1", "configs/a71_section_su2.cfg", "tests/test_airfoil_separation.py",
    "SEAGATE_STORAGE.md",
    "integrations/airfoil_separation.py", "integrations/airfoil_viscous_research.py",
    "configs/a71_auxiliary_drag.json", "integrations/auxiliary_drag.py",
    "integrations/auxiliary_drag_policy.py", "integrations/auxiliary_drag_training.py", "tests/test_auxiliary_drag.py",
    "integrations/flow_rom.py", "integrations/flow_rom_benchmark.py", "integrations/su2_rom_snapshots.py",
    "integrations/windai_rom_snapshots.py", "tests/test_flow_rom.py",
    "integrations/su2_lift_bracket.py", "tests/test_su2_lift_bracket.py", "tests/test_airfoil_viscous_control.py",
    "integrations/airfoil_publication_discovery.py",
    "integrations/native_case_storage.py", "integrations/a71_cad_handoff.py",
    "integrations/wing_advisor_continuous.py", "integrations/wing_advisor_synthetic_policy.py",
    "integrations/wing_search_services.py",
    "integrations/seagate_offload.py", "integrations/seagate_replay_compaction.py",
    "integrations/seagate_progress_backup.py", "integrations/relocate_legacy_fleet_zips.py",
    "integrations/airfoil_shape_geometry.py", "integrations/airfoil_shape_search.py",
    "tests/test_airfoil_shape_geometry.py", "tests/test_airfoil_shape_search.py",
    "integrations/airfoil_continuous.py", "integrations/airfoil_continuous_qwen.py",
    "integrations/airfoil_training_replay.py", "integrations/wing_search_reference.py",
    "integrations/wing_search_continuous.py", "integrations/wing_search_resources.py",
    "integrations/airfoil_paper_benchmark.py", "integrations/airfoil_paper_vtdd.py",
    "integrations/airfoil_tandem.py", "integrations/airfoil_tandem_optimize.py",
    "integrations/airfoil_fivefold.py", "integrations/airfoil_comparators.py",
    "integrations/airfoil_data_fixed_lift.py", "integrations/airfoil_data_transonic.py",
    "integrations/airfoil_data_subsonic.py", "integrations/qwen_review.py",
    "integrations/ham2d_drag_benchmark.py", "integrations/windai_turbulent_source.py",
    "integrations/windai_polar_benchmark.py", "integrations/windai_field_pilot.py",
    "integrations/windai_field_acquire.py", "integrations/windai_pressure_lift.py",
    "integrations/windai_field_benchmark.py", "integrations/gs_ed.py", "integrations/gs_ed_fivefold.py",
    "integrations/gs_ed_selected.py", "integrations/a71_gs_ed.py", "integrations/a71_pitch_search.py",
    "Run-A71PitchSearch.ps1",
    "integrations/superwing_adapt.py",
    "integrations/vspaero_airfoil_study.py", "integrations/vspaero_airfoil_optimize_native.py",
    "integrations/github_progress.py", "integrations/github_progress_snapshot.py",
    "ps/core.py", "requirements.txt",
)


def read_bytes(path):
    for retry in range(4):
        try:
            return path.read_bytes()
        except PermissionError:
            if retry == 3:
                raise
            time.sleep(.04 * (retry + 1))


def read_json(path):
    return json.loads(read_bytes(path).decode("utf-8-sig"))


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scrub(value, root):
    if isinstance(value, str):
        pattern = re.escape(root.as_posix()).replace("/", r"[\\/]")
        normalized = re.sub(pattern, "workspace", value, flags=re.IGNORECASE)
        if normalized != value:
            normalized = normalized.replace("\\", "/")
        return HOME_PATH.sub("<local-path>", normalized)
    if isinstance(value, list):
        return [scrub(entry, root) for entry in value]
    if isinstance(value, dict):
        return {key: scrub(entry, root) for key, entry in value.items()}
    return value


def checked_path(path, base):
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(base):
        raise ValueError(f"Source path leaves its expected directory: {path.name}")
    return resolved


def locate_receipt(text, authorized):
    folder = Path(text).resolve(strict=True)
    for parent in authorized:
        if folder.is_relative_to(parent):
            parts = folder.relative_to(parent).parts
            if len(parts) == 3 and all(IDENTIFIER.fullmatch(part) for part in parts):
                return folder, "/".join(parts)
    raise ValueError("The selected native receipt is outside the expected airfoil run folders")


def local_receipt_id(path):
    parts = Path(path).parts[-3:]
    if len(parts) == 3 and all(IDENTIFIER.fullmatch(part) for part in parts):
        return "/".join(parts)
    return None


def normalized_point(point):
    output = {key: point[key] for key in POINT_FIELDS if key in point}
    if receipt_id := local_receipt_id(point.get("receipt_path", "")):
        output["local_receipt_id"] = receipt_id
    return output


def snapshot_leader(files, role, record, authorized, contract):
    points = record.get("points", record.get("matched_points"))
    if record.get("status") != "matched" or not points or len(points) != len(contract["lift_targets"]):
        raise ValueError(f"The {role} record lacks the complete matched-lift profile")
    normalized = {key: record[key] for key in
                  ("id", "status", "offsets", "source", "generation", "mean_drag_ratio",
                   "mean_drag_improvement_percent", "max_extra_abs_cmy") if key in record}
    normalized["points"] = []
    for point, target in zip(points, contract["lift_targets"], strict=True):
        folder, receipt_id = locate_receipt(point["receipt_path"], authorized)
        receipt = read_json(checked_path(folder / "result.json", folder))
        outputs = [point["actual_cl"], point["cdiw"], point["cmy"]]
        if (receipt["status"] != "accepted" or set(receipt["files"]) != set(REPLAY_FILES)
                or len(receipt["rows"]) != 1 or receipt["rows"][0]["outputs"] != outputs
                or point["status"] != "matched" or point["target_cl"] != target
                or abs(outputs[0] - target) > contract["lift_tolerance"]):
            raise ValueError(f"The {role} native evidence does not match the recorded lift point")
        directory = f"evidence/{role}/cl-{round(100 * target):03}"
        original_hashes = receipt["files"]
        published = {}
        for name in REPLAY_FILES:
            data = read_bytes(checked_path(folder / name, folder))
            if sha(data) != original_hashes[name]:
                raise ValueError(f"Native evidence digest mismatch for {role}/{name}")
            if name in PUBLISHED_REPLAY_FILES:
                files[f"{PREFIX}/{directory}/{name}"] = data
                published[name] = original_hashes[name]
        files[f"{PREFIX}/{directory}/receipt.json"] = json_bytes({
            "id": receipt["id"],
            "status": receipt["status"],
            "rows": receipt["rows"],
            "requested_angles_deg": receipt["requested_angles_deg"],
            "geometry_readback": receipt["geometry_readback"],
            "original_file_sha256": original_hashes,
            "published_file_sha256": published,
        })
        normalized["points"].append({
            **normalized_point(point), "local_receipt_id": receipt_id, "evidence": f"{directory}/receipt.json",
        })
    return normalized


def completed_trials(database):
    uri = database.resolve(strict=True).as_uri() + "?mode=ro"
    buckets = defaultdict(list)
    with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        rows = connection.execute("""
            SELECT id, fore, aft, generation, source, state, score, pitch, result
            FROM trials WHERE state <> 'queued' AND source <> 'prior-native'
            ORDER BY generation, id
        """)
        for row in rows:
            source = json.loads(row["result"])
            generation = row["generation"]
            bucket = (generation - 1) // 16 * 16 + 1
            buckets[bucket].append({
                "id": row["id"], "generation": generation, "source": row["source"], "state": row["state"],
                "fore_camber_offset_over_chord": row["fore"] / 1_000_000,
                "aft_camber_offset_over_chord": row["aft"] / 1_000_000,
                "mean_drag_ratio": row["score"], "max_extra_abs_cmy": row["pitch"],
                "points": [normalized_point(point) for point in source.get("points", ())],
            })
    return buckets


def qwen_summaries(directory):
    latest = {}
    for path in sorted(directory.glob("batch-*.json"), reverse=True):
        receipt = read_json(path)
        tag = receipt.get("model_tag")
        if (receipt.get("status") != "reviewed" or tag in latest
                or receipt.get("model") not in {"standard", "abliterated"}
                or not HEX_DIGEST.fullmatch(receipt.get("request_sha256", ""))):
            continue
        latest[tag] = {key: receipt[key] for key in ("batch", "status", "focus", "model", "model_tag",
                      "prompt_version", "request_sha256", "facts", "supporting_fields") if key in receipt}
        if len(latest) == 2:
            break
    return list(latest.values())


def add_research_artifacts(files, root, work, continuous, research):
    for name in ("airfoil_training_baseline_audit.json", "wing_training_baseline_audit.json"):
        path = research / "artifacts" / name
        if path.is_file():
            files[f"{PREFIX}/benchmarks/{name}"] = json_bytes(scrub(read_json(checked_path(path, research)), root))
    replay = work / "vspaero_optimum/training-matched/summary.json"
    if replay.is_file():
        files[f"{PREFIX}/benchmarks/native-training-replay.json"] = json_bytes(
            scrub(read_json(checked_path(replay, work)), root))
    paper_output = continuous / "superfoil-vtdd-prediction"
    for relative in ("paper-sources.json", "superfoil-ft-scalar-replay.json", "superfoil-vtdd-train-rows.txt"):
        path = checked_path(continuous / relative, continuous)
        data = json_bytes(scrub(read_json(path), root)) if path.suffix == ".json" else read_bytes(path)
        files[f"{PREFIX}/benchmarks/{relative}"] = data
    paper_report = read_json(paper_output / "report.json")
    model_bytes = read_bytes(paper_output / "model.pt")
    split = files[f"{PREFIX}/benchmarks/superfoil-vtdd-train-rows.txt"]
    if (sha(model_bytes) != paper_report["checkpoint_sha256"]
            or sha(split) != paper_report["source_train_rows_sha256"]):
        raise ValueError("The research split or local prediction checkpoint differs from its benchmark report")
    files[f"{PREFIX}/benchmarks/superfoil-vtdd-prediction/report.json"] = json_bytes(scrub(paper_report, root))
    files[f"{PREFIX}/benchmarks/superfoil-vtdd-prediction/model.pt"] = model_bytes

    archive = work / "vspaero_native/thin_camber"
    manifest_bytes = read_bytes(archive / "manifest.json")
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    data = read_bytes(archive / "dataset.npz")
    if sha(data) != manifest["dataset_sha256"]:
        raise ValueError("The authored native training set differs from its benchmark manifest")
    native_prefix = f"{PREFIX}/native-study"
    files[f"{native_prefix}/dataset.npz"] = data
    files[f"{native_prefix}/manifest.json"] = json_bytes(scrub(manifest, root))
    files[f"{native_prefix}/source-fingerprints.json"] = json_bytes({
        "original_manifest_sha256": sha(manifest_bytes), "dataset_sha256": sha(data),
        "public_view": "Machine paths are made workspace-relative in the published JSON.",
    })

    fivefold = research / "artifacts/airfoil_fivefold/vspaero-native"
    for name in ("protocol.json", "summary.json", "validation.json"):
        files[f"{native_prefix}/fivefold/{name}"] = json_bytes(scrub(read_json(fivefold / name), root))
    for fold in range(1, 6):
        name = f"fold-{fold}"
        base = fivefold / name
        comparison = read_json(base / "comparison.json")
        model = read_bytes(base / "checkpoint/model.pt")
        if sha(model) != comparison["checkpoint_sha256"]:
            raise ValueError(f"The archived weights do not match the {name} comparison receipt")
        files[f"{native_prefix}/fivefold/{name}/comparison.json"] = json_bytes(scrub(comparison, root))
        files[f"{native_prefix}/fivefold/{name}/checkpoint/model.pt"] = model
        for checkpoint_file in ("model.json", "report.json", "splits.json"):
            files[f"{native_prefix}/fivefold/{name}/checkpoint/{checkpoint_file}"] = json_bytes(
                scrub(read_json(base / "checkpoint" / checkpoint_file), root))


def expanded_status_snapshot(work, root):
    """Publish the optional expanded lane summary without copying its local evidence store."""
    directory = work / "shape_search"
    try:
        directory = checked_path(directory, work)
        status = read_json(checked_path(directory / "status.json", directory))
    except (OSError, ValueError):
        return None
    if not isinstance(status, dict) or status.get("schema") != "pavana-expanded-airfoil-search-v1":
        return None
    published = {key: status[key] for key in (
        "schema", "updated_utc", "phase", "parameter_names", "bounds", "shape_basis", "baseline_id", "worker_count",
        "active", "legacy_target", "legacy_active", "aggregate_active", "slot_limit", "new_trials", "native_gate",
        "legacy_incumbent_vs_training_percent", "full_aircraft_benchmark_verified",
    ) if key in status}
    for name in ("best_drag", "best_pitch_eligible"):
        leader = status.get(name)
        if not isinstance(leader, dict):
            published[name] = None
            continue
        published[name] = {key: leader[key] for key in (
            "id", "run_id", "candidate_id", "status", "offsets", "improvement_vs_section11_percent", "max_extra_abs_cmy",
            "improves_at_all_lift_points", "pitch_preference_met", "native_gate", "full_aircraft_benchmark_verified",
        ) if key in leader}
        points = leader.get("points")
        published[name]["points"] = [
            {key: point[key] for key in POINT_FIELDS if key in point}
            for point in points if isinstance(point, dict)
        ] if isinstance(points, list) else []
    return scrub(published, root)


def build_snapshot(root: Path) -> dict[str, bytes]:
    """Collect completed measurements and selected evidence without mutating the worker."""
    root = root.resolve(strict=True)
    research = checked_path(root / CODE_ROOT, root)
    work = checked_path(root / WORK, root)
    continuous = checked_path(work / "continuous", work)
    previous = checked_path(work / "vspaero_optimum/native", work)
    from .native_case_storage import external_case_root

    external = external_case_root("continuous")
    authorized = (checked_path(continuous / "native", continuous), previous)
    if external is not None:
        authorized += (external.resolve(strict=True),)
    status = read_json(continuous / "status.json")
    contract = read_json(continuous / "contract.json")
    prior = read_json(previous / "summary.json")
    files = {}

    for name in CODE_FILES:
        path = research / name
        if path.is_file():
            files[f"{CODE_PREFIX}/{name}"] = read_bytes(checked_path(path, research))

    files[f"{PREFIX}/contract.json"] = json_bytes(contract)
    leaders = {"baseline": snapshot_leader(files, "baseline", prior["baseline"], authorized, contract)}
    for role, name in (("best-drag", "best_drag"), ("lower-moment", "best_moment_tradeoff")):
        if status.get(name):
            leaders[role] = snapshot_leader(files, role, status[name], authorized, contract)
    trials = completed_trials(continuous / "search.sqlite3")
    trial_index = []
    for bucket, rows in sorted(trials.items()):
        name = f"trials/generations-{bucket:06}-{bucket + 15:06}.json"
        files[f"{PREFIX}/{name}"] = json_bytes(rows)
        trial_index.append({"path": name, "completed": len(rows)})
    paper = status["paper_benchmark"]
    expanded_path = "expanded-search/status.json"
    try:
        expanded = expanded_status_snapshot(work, root)
        if expanded is not None:
            files[f"{PREFIX}/{expanded_path}"] = json_bytes(expanded)
    except (TypeError, ValueError):
        expanded = None
    files[f"{PREFIX}/status.json"] = json_bytes({
        "phase": status["phase"], "new_trials": status["new_trials"], "focus": status.get("next_focus"),
        "parallelism": {"worker_count": status.get("worker_count", 8), "solver_threads": status.get("solver_threads", 2)},
        "leaders": leaders, "completed_trial_shards": trial_index,
        **({"expanded_search_status": expanded_path} if expanded is not None else {}),
        "matched_training_baseline": scrub(status.get("matched_training_baseline"), root),
        "best_vs_training_baseline": status.get("best_vs_training_baseline"),
        "paper_benchmark": {"status": paper.get("status"), "passed": paper.get("passed"),
                            "details": "benchmarks/paper-sources.json"},
    })
    files[f"{PREFIX}/qwen/latest.json"] = json_bytes(scrub(qwen_summaries(continuous / "qwen"), root))
    add_research_artifacts(files, root, work, continuous, research)
    refresh = root / "work/sheet_refresh_2026-12-02"
    refresh_prefix = f"{PREFIX}/benchmarks/2026-12-02-workbook"
    readme_text = README
    if expanded is not None:
        readme_text += "\n[Expanded four-control search](expanded-search/status.json) reports its measured leaders and slot allocation.\n"
    if (refresh / "README.md").is_file():
        refresh = checked_path(refresh, root)
        files[f"{refresh_prefix}/README.md"] = read_bytes(checked_path(refresh / "README.md", refresh))
        for name in (
            "superwing/transfer/report.json", "stanford/refined/manifest.json", "stanford/refined/verification.json",
            "airfrans/acquisition.json", "fe_ramlp/report.json", "fe-ramlp-reference/demo_result.json",
            "throughput/run-20261203T041551715064Z/benchmark.json",
        ):
            path = refresh / name
            if path.is_file():
                files[f"{refresh_prefix}/{name}"] = json_bytes(scrub(read_json(checked_path(path, refresh)), root))
        readme_text += "\n[December 2 workbook and FE-RAMLP evaluation](benchmarks/2026-12-02-workbook/README.md).\n"
    features = root / "work/pointnet_features_2026-12-02"
    if (features / "README.md").is_file():
        features = checked_path(features, root)
        feature_prefix = f"{PREFIX}/benchmarks/pointnet-wall-fourier"
        files[f"{feature_prefix}/README.md"] = read_bytes(checked_path(features / "README.md", features))
        for name in ("ablate_pointnet.py", "verify_ablation.py"):
            path = features / name
            if path.is_file():
                files[f"{feature_prefix}/{name}"] = read_bytes(checked_path(path, features))
        for name in ("stanford/report.json", "stanford/verification.json", "fe-ablation/report.json",
                     "fe-ablation/verified_replay.json"):
            path = features / name
            if path.is_file():
                files[f"{feature_prefix}/{name}"] = json_bytes(scrub(read_json(checked_path(path, features)), root))
        readme_text += "\n[PointNet wall-distance and Fourier test](benchmarks/pointnet-wall-fourier/README.md).\n"
    windai = research / "artifacts/airfoil_tandem"
    for name in ("windai-paper-method/RESEARCH_FRONTIER.md", "windai-paper-method/scalar-report.json",
                 "windai-paper-method/field-pilot.json", "windai-paper-method/pressure-lift-audit.json",
                 "windai-paper-method/field-cohort-report.json",
                 "ham2d_drag_challenge/baseline.json",
                 "ham2d_drag_challenge/gs-ed-selected-screened/proposals.json",
                 "ham2d_drag_challenge/archive-reference.dat"):
        artifact = windai / name
        if artifact.is_file():
            artifact = checked_path(artifact, research)
            contents = json_bytes(scrub(read_json(artifact), root)) if artifact.suffix == ".json" else read_bytes(artifact)
            files[f"{PREFIX}/benchmarks/{name}"] = contents
    if f"{PREFIX}/benchmarks/windai-paper-method/scalar-report.json" in files:
        readme_text += "\n[Wind AI Bench replication and research frontier](benchmarks/windai-paper-method/RESEARCH_FRONTIER.md).\n"
    gs_ed = research / "artifacts/airfoil_fivefold/gs-ed"
    for name in ("vspaero-native", "transonic-vtdd", "transonic-fixed-lift", "subsonic-ham2d"):
        path = gs_ed / f"{name}.json"
        if path.is_file():
            files[f"{PREFIX}/benchmarks/gs-ed/{name}.json"] = json_bytes(scrub(read_json(checked_path(path, research)), root))
    if f"{PREFIX}/benchmarks/gs-ed/vspaero-native.json" in files:
        readme_text += "\n[GS-ED fivefold comparisons](benchmarks/gs-ed/) include forward and matched archive scores.\n"
    latest_folds = research / "artifacts/airfoil_fivefold/2026-12-07"
    for name in ("README.md", "benchmark-frontier.json", "stanford-field-slices.json", "windai-field-slices.json",
                 "su2-rae2822-public.json", "vspaero-native.json", "transonic-vtdd.json",
                 "transonic-fixed-lift.json", "subsonic-ham2d.json", "windai-scalars.json", "wing-spanwise.json"):
        path = latest_folds / name
        if path.is_file():
            path = checked_path(path, research)
            data = (json_bytes(scrub(read_json(path), root)) if path.suffix == ".json" else read_bytes(path))
            files[f"{PREFIX}/benchmarks/fivefold-2026-12-07/{name}"] = data
    if f"{PREFIX}/benchmarks/fivefold-2026-12-07/README.md" in files:
        readme_text += "\n[December 7 fivefold replay and published benchmarks](benchmarks/fivefold-2026-12-07/).\n"
    files[f"{PREFIX}/README.md"] = readme_text.encode("utf-8")
    return files


README = """# Continuous A-71 airfoil progress

[Current results](status.json) records the design leaders, changes in matched-lift
induced drag, pitching moment, and the index of completed trial summaries.
[Engineering contract](contract.json) gives the lift targets, run settings, and
the archived baseline identity.

- [Completed trials](trials/) records both matched and unsuccessful trials in
  generation ranges. Only the range receiving new results needs a content update.
- [Native evidence](evidence/) contains the baseline, drag leader, and pitching
  moment tradeoff. Each point includes coefficients, solver tables, geometry, and
  a receipt with SHA-256 hashes for the published files and the original run.
- [Paper comparisons](benchmarks/) provides the measured scoring results, official
  split definition, and the locally trained prediction checkpoint.
- [Native training study](native-study/) preserves the project-generated training
  array and five-fold results, including the fitted model checkpoints.
- [Qwen suggestions](qwen/latest.json) records the latest validated advice from
  each local model and the engineering facts it cited.

VSPAERO measures isolated-wing induced drag at matched lift. The published
SuperFoil predictions and the outstanding two-dimensional total-drag optimization
benchmark have their own criteria. Host-specific paths in exported JSON are
workspace-relative. Original source digests preserve the lineage of the fitted
models. Public source corpora are available through the cited paper and dataset
links.
"""
