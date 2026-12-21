"""Install a source-pinned published section and replay the matched native wing screen."""
from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path
import re
from urllib.parse import urlparse

import numpy as np

from ps.core import digest, finite, legacy, read, save, utc
from . import airfoil_shape_search as expanded
from . import airfoil_viscous_research as viscous
from . import vspaero_airfoil_optimize_native as native
from . import vspaero_airfoil_study as study


SCHEMA = "pavana-published-native-wing-reference-v1"
FILENAME = "native-reference.json"
ARTICLE_FIELDS = ("title", "doi_url", "data_url", "source_geometry_id")
DEFAULT_SWEEPS = (study.ANGLES, (-2., 0., 2., 4.))
REPLAY_TIMEOUT_S = 180


def source_section(directory, provenance_path):
    provenance_path = provenance_path.resolve(strict=True)
    if provenance_path.parent != directory:
        raise ValueError("Published geometry provenance must be staged in the literature directory")
    source_hash = digest(provenance_path)
    provenance = read(provenance_path)
    candidate = provenance["candidate_id"]
    if (re.fullmatch(r"[a-z][a-z0-9-]{2,39}", candidate) is None
            or re.fullmatch(r"con|prn|aux|nul|com[0-9]|lpt[0-9]", candidate)):
        raise ValueError("Invalid published-airfoil candidate ID")
    if any(not isinstance(provenance.get(key), str) or not provenance[key].strip() for key in ARTICLE_FIELDS):
        raise ValueError("Published design requires primary-source and geometry identifiers")
    if any(urlparse(provenance[key]).scheme != "https" or not urlparse(provenance[key]).netloc
           for key in ("doi_url", "data_url")):
        raise ValueError("Published design requires HTTPS publication and data URLs")
    coordinates = (directory / provenance["coordinates_path"]).resolve(strict=True)
    if coordinates.parent != directory or digest(coordinates) != provenance["coordinates_sha256"]:
        raise ValueError("Published coordinate file differs from its staged provenance")
    surfaces = viscous.read_section(coordinates)
    profile = np.stack([np.interp(study.X, side[:, 0], side[:, 1]) for side in surfaces])
    if not np.all(profile[0, 1:-1] > profile[1, 1:-1]) or profile[0, -1] < profile[1, -1]:
        raise ValueError("Published section surfaces intersect on the native chord grid")
    if digest(provenance_path) != source_hash or digest(coordinates) != provenance["coordinates_sha256"]:
        raise ValueError("Published geometry changed while its profile was prepared")
    provenance = {**provenance, "paper": provenance["title"], "doi": provenance["doi_url"]}
    return provenance, coordinates, profile, source_hash


def native_contract(pin):
    legacy_contract = pin["legacy_contract"]
    return {
        "lineage": legacy_contract["lineage"], "lift_tolerance": legacy_contract["lift_tolerance"],
        "lift_targets": legacy_contract["lift_targets"], "mesh": legacy_contract["mesh"],
        "wake_nodes": legacy_contract["wake_nodes"], "wake_iterations": legacy_contract["wake_iterations"],
        "wake_relaxation": legacy_contract["wake_relaxation"], "flight_conditions": pin["flight_conditions"],
        "solver_threads": 1, "station_index": study.STATION, "drag_metric": "CDiw",
    }


def verify_point(point, target, directory, profile, contract):
    case = Path(point["receipt_path"]).resolve(strict=True)
    if (case.parent.parent != directory or not re.fullmatch(r"attempt-\d{3,}", case.name)
            or point["target_cl"] != target or point["status"] != "matched"
            or abs(finite(point["actual_cl"], "measured lift") - target) > contract["lift_tolerance"]):
        raise ValueError("Reference receipt is outside the candidate directory or misses matched lift")
    finite(point["cdiw"], "induced drag", positive=True)
    finite(point["cmy"], "pitching moment")
    angle = finite(point["alpha_deg"], "angle of attack")
    receipt_path = case / "result.json"
    receipt_hash = digest(receipt_path)
    if "receipt_sha256" in point and point["receipt_sha256"] != receipt_hash:
        raise ValueError("Published-airfoil solver receipt changed after replay")
    expanded.original.verify_receipt(point)
    receipt = read(receipt_path)
    ref = contract["flight_conditions"]
    script = study.script(ref, study.THIN, angles=(angle,), solver_threads=contract["solver_threads"])
    key = native.native_case_identity(contract["lineage"], profile, script, allow_section_thickness_change=True)
    row, = receipt["rows"]
    if (receipt["id"] != key or case.parent.name != key[:20] or receipt["requested_angles_deg"] != [angle]
            or receipt["solver_threads"] != contract["solver_threads"] or Path(receipt["path"]).resolve() != case
            or (case / "acquire.vspscript").read_text(encoding="utf8") != script
            or row["accepted"] is not True or row["history_polar_agree"] is not True):
        raise ValueError("Published-airfoil solver receipt disagrees with the pinned input identity")
    native.verify_inputs(case / "point.vspaero", ref, (angle,), study.THIN)
    study.geometry_readback(case, profile, study.THIN, allow_section_thickness_change=True)
    if digest(receipt_path) != receipt_hash:
        raise ValueError("Published-airfoil solver receipt changed during readback")
    return {**point, "receipt_sha256": receipt_hash}


def load_reference(work, pin):
    """Return an eligible matched wing reference only when the raw evidence still verifies."""
    directory = (Path(work) / "literature").resolve(strict=True)
    receipt_path = directory / FILENAME
    receipt_hash = digest(receipt_path)
    record = read(receipt_path)
    contract = native_contract(pin)
    if record["schema"] != SCHEMA or record["status"] != "matched" or record["native_contract"] != contract:
        raise ValueError("Published reference and active native comparison settings differ")
    provenance, coordinates, profile, source_hash = source_section(directory, Path(record["provenance_path"]))
    if (record["candidate_id"] != provenance["candidate_id"] or record["provenance_sha256"] != source_hash
            or record["section_sha256"] != provenance["coordinates_sha256"] or Path(record["section_path"]) != coordinates):
        raise ValueError("Published reference and exact geometry provenance differ")
    candidate_directory = (directory / "native" / record["candidate_id"]).resolve(strict=True)
    points = [verify_point(point, target, candidate_directory, profile, contract)
              for point, target in zip(record["points"], native.TARGETS, strict=True)]
    if len({point["receipt_sha256"] for point in points}) != len(native.TARGETS) or digest(receipt_path) != receipt_hash:
        raise ValueError("Published reference must bind three distinct, immutable direct solver points")
    return {**record, "points": points, "provenance": provenance, "reference_path": str(receipt_path),
            "reference_sha256": receipt_hash, "mean_cdiw": math.fsum(p["cdiw"] for p in points) / len(points)}


def replay(work, provenance_path, pin, ref):
    directory = (Path(work) / "literature").resolve(strict=True)
    provenance, coordinates, profile, source_hash = source_section(directory, provenance_path)
    target_path = directory / FILENAME
    if target_path.exists():
        active = load_reference(work, pin)
        if active["provenance_sha256"] != source_hash:
            raise ValueError("A different verified reference already exists in this campaign")
        return active
    candidate = provenance["candidate_id"]
    candidate_directory = directory / "native" / candidate
    contract = native_contract(pin)
    cohort = replace(study.THIN, directory=candidate_directory)

    def solve(angles):
        result = native.native_cases(candidate_directory, profile, angles, ref, cohort, contract["lineage"],
                                     REPLAY_TIMEOUT_S, solver_threads=1,
                                     allow_section_thickness_change=True)
        print(f"{candidate} alpha={angles}: {result['status']} {result.get('error', '')}", flush=True)
        return result

    with study.lock(cohort):
        for angles in DEFAULT_SWEEPS:
            sweep = solve(angles)
            if sweep["status"] == "accepted":
                lift = [row["outputs"][0] for row in sweep["rows"]]
                if lift[0] <= native.TARGETS[0] and lift[-1] >= native.TARGETS[-1]:
                    break
        else:
            raise RuntimeError("Published-airfoil VSPAERO sweep did not bracket the required lift targets")
        points = []
        for target in native.TARGETS:
            point = native.matched_point(target, sweep["rows"], solve)
            point.pop("attempts", None)
            if point["status"] != "matched":
                raise RuntimeError(f"Published reference CL={target} did not converge: {point.get('error')}")
            points.append(verify_point(point, target, candidate_directory, profile, contract))
        save(target_path, {
            "schema": SCHEMA, "status": "matched", "created_utc": utc(),
            "candidate_id": candidate, "native_contract": contract, "points": points,
            "provenance_path": str(provenance_path.resolve()), "provenance_sha256": source_hash,
            "section_path": str(coordinates), "section_sha256": provenance["coordinates_sha256"],
            "scope": "Published section installed at A-71's isolated wing interior station, native induced drag",
        })
    return load_reference(work, pin)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args(argv)
    legacy()
    pin, _, ref, *_ = expanded.setup(expanded.original.STATE)
    reference = replay(args.work, args.provenance, pin, ref)
    print(f"{reference['candidate_id']} mean CDiw {reference['mean_cdiw']:.12f}")
    print(reference["reference_path"])


if __name__ == "__main__":
    main()
