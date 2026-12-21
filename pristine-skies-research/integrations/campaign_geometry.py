"""Versioned geometry-only screening across separate and combined design changes."""

import argparse
import math
from pathlib import Path

import numpy as np

from ps.core import PROJECT, ROOT, digest, identity, legacy, read, save
from ps.geometry import GEOMETRY_REVISION, build, layout, parameters
from .research_campaign import BENCHMARK, SETTINGS, STATE, admission, passive_resources, validate_benchmark


FAMILY = "PS-RL-B00"
CHANGES = {
    "planform": {"span_m": 39.69, "area_m2": 205.4, "taper": .275},
    "twist": {"tip_twist_deg": -1.15},
    "thickness": {"tc": .1215},
    "fuselage": {"body_length_m": 39.7},
    "empennage": {"tail_area_m2": 28.5, "tail_x_m": 34.1},
}
COMBINATIONS = (("planform", "thickness"), ("planform", "empennage"),
                ("fuselage", "empennage"), tuple(CHANGES))


def combine(parts, changes=CHANGES):
    merged = {}
    for part in parts:
        overrides = changes[part]
        if set(merged).intersection(overrides):
            raise ValueError(f"Component parameter overlap at {part}")
        merged.update(overrides)
    return merged


def screen(overrides, span_limit):
    params = parameters(FAMILY, overrides)
    geo = layout(FAMILY, params)
    wing = geo["wings"][0]
    tail = next(item for item in geo["wings"] if item["name"] == "PS_HorizontalTail")
    chords, stations = wing["chord"], wing["y"]
    area = sum((end - start) * (inner + outer)
               for start, end, inner, outer in zip(stations, stations[1:], chords, chords[1:]))
    screens = {
        "strictly_ordered_stations": all(b > a for a, b in zip(stations, stations[1:])),
        "positive_main_wing_chords": all(chord > 0 for chord in chords),
        "planform_area_closes": math.isclose(area, geo["Sref_m2"], abs_tol=1e-8),
        "span_within_limit": geo["span_m"] <= span_limit,
        "positive_horizontal_tail_arm": tail["x"] + .25 * tail["chord"][0] > geo["cg_reference_x_m"],
    }
    return params, {"area_m2": area, "span_m": geo["span_m"], "aspect_ratio": geo["aspect_ratio"],
                    "mac_m": geo["MAC_m"], "wing_station_m": stations, "chord_m": chords,
                    "nominal_section_depth_m": [chord * tc for chord, tc in zip(chords, wing["tc"])],
                    "screen_checks": screens, "geometry_screen_pass": all(screens.values())}


def variant_rows(span_limit, benchmark_hash):
    base_params, _ = screen({}, span_limit)
    parent = identity({"family": FAMILY, "parameters": base_params, "geometry_revision": GEOMETRY_REVISION,
                       "benchmark": benchmark_hash})
    rows = []
    for parts in ((), *((name,) for name in CHANGES), *COMBINATIONS):
        params, measured = screen(combine(parts), span_limit)
        candidate = identity({"parent": parent, "parameters": params}) if parts else parent
        rows.append({"candidate_id": candidate, "parent_id": parent if parts else None, "components": parts,
                     "parameters": params, "geometry": measured, "drag": None, "burned_block_fuel_kg": None,
                     "verification": "geometry_screen_only" if measured["geometry_screen_pass"] else "geometry_screen_failed"})
    if len({row["candidate_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate aircraft in geometry design")
    return rows


def perturb_section(path):
    xy = np.loadtxt(path, skiprows=1)
    leading = int(np.argmin(xy[:, 0]))
    upper, lower = xy[:leading + 1][::-1], xy[leading:]
    for surface in (upper, lower):
        if surface[0, 0] != 0 or surface[-1, 0] != 1 or np.any(np.diff(surface[:, 0]) <= 0):
            raise ValueError("Expected monotone unit-chord Selig surfaces")
    angles = np.linspace(0, np.pi, 201)
    x = (1 - np.cos(angles)) / 2
    top, bottom = [np.interp(x, surface[:, 0], surface[:, 1]) for surface in (upper, lower)]
    thickness, camber = top - bottom, .5 * (top + bottom)
    # Two independent smooth CST-style basis terms conserve leading and trailing endpoints.
    class_term = np.sqrt(x) * (1 - x)
    definitions = [(.001, 0.), (-.001, 0.), (0., .003), (.001, .003)]
    for camber_weight, thickness_weight in definitions:
        midline = camber + camber_weight * class_term * (1 - x) ** 2
        width = thickness + thickness_weight * class_term * (2 * x * (1 - x))
        if not np.all(np.isfinite(width)) or not np.all(width[1:] > 0) or abs(width[0]) > 1e-12:
            raise ValueError("A section perturbation closes or crosses the airfoil surface")
        upper_new, lower_new = midline + width / 2, midline - width / 2
        contour = np.vstack((np.column_stack((x[::-1], upper_new[::-1])), np.column_stack((x[1:], lower_new[1:]))))
        yield {"camber_weight": camber_weight, "thickness_weight": thickness_weight,
               "maximum_tc": float(width.max()), "tc_at_x": float(x[np.argmax(width)]),
               "trailing_edge_gap_over_chord": float(width[-1]), "coordinates": contour}


def study(directory, cad=False):
    config = read(SETTINGS)
    validate_benchmark(config)
    span_limit = read(BENCHMARK)["requirements"]["span"]["unfolded_span_m_max"]
    variants = variant_rows(span_limit, config["frozen_benchmark_sha256"])
    directory.mkdir(parents=True, exist_ok=True)
    source = PROJECT / "02_Data_and_Sources/airfoil/sc20412_selig.dat"
    source_sha = digest(source)
    sections = []
    for section in perturb_section(source):
        contour = section.pop("coordinates")
        candidate_id = identity({"source": source_sha, "section": section})
        path = directory / f"section-{candidate_id[:16]}.dat"
        if not path.is_file():
            np.savetxt(path, contour, fmt="%.10f", header="PAVANA SC(2)-0412 research perturbation", comments="")
        sections.append({**section, "id": candidate_id, "artifact": path.name, "sha256": digest(path),
                         "parent_sha256": source_sha})
    selected = variants[-1]
    native = None
    if cad:
        mode, hold = admission(config, "schoolwork", passive_resources(directory))
        if hold or not selected["geometry"]["geometry_screen_pass"]:
            raise RuntimeError(hold or "Geometry screen rejected the combined candidate")
        legacy()
        from continuous import process_lock

        with process_lock(ROOT / "artifacts/native-worker.lock"):
            receipt = build(FAMILY, selected["parameters"], directory / "cad" / selected["candidate_id"][:20])
        bounds = receipt["native_bounds_m"]
        actual_span = bounds[1][1] - bounds[0][1]
        native = {"model": str(Path(receipt["model"]).relative_to(directory)), "model_sha256": receipt["model_sha256"],
                  "surface_triangles": receipt["triangles"], "wetted_area_m2": receipt["wetted_area_m2"],
                  "native_span_m": actual_span, "native_span_limit_pass": actual_span <= span_limit,
                  "status": "OpenVSP geometry and CompGeom only", "admission_mode": mode,
                  "airfoil_basis": "Existing pipeline SC(2)-0412 thickness setting. Separate section artifacts were not installed."}
    report = {"classification": "geometry_only", "state_of_full_aircraft_feasibility": "unresolved",
              "benchmark_sha256": config["frozen_benchmark_sha256"], "geometry_revision": GEOMETRY_REVISION,
              "aircraft": variants, "airfoil_sections": sections, "native": native}
    save(directory / "geometry_study.json", report)
    save(directory / "campaign_summary.json", {
        "scope": "B00 planform, incidence, thickness, fuselage and tail geometry checks. No inferences about drag or fuel.",
        "aircraft_count_including_parent": len(variants), "component_combinations": len(COMBINATIONS),
        "screened_geometry_passes": sum(row["geometry"]["geometry_screen_pass"] for row in variants),
        "independent_section_perturbations": len(sections), "native_cad_export": native is not None,
        "baseline_aspect_ratio": variants[0]["geometry"]["aspect_ratio"],
        "combined_aspect_ratio": selected["geometry"]["aspect_ratio"],
        "native_span_limit_pass": native["native_span_limit_pass"] if native else None,
        "aerodynamic_validation": "pending",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cad", action="store_true", help="Generate one combined OpenVSP candidate without VSPAERO")
    args = parser.parse_args()
    study(STATE / "geometry_screen", args.cad)
