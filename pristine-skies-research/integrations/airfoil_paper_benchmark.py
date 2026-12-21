"""Author-protocol eligibility and a scalar SuperFoil replay diagnostic."""

from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import numpy as np

from ps.core import save


WORK = Path(__file__).resolve().parents[3] / "work/airfoil_tandem"
VERSION = "airfoil-paper-benchmark-v1"
SOURCES = {
    "superfoil_ft": {
        "archive": "transonic_fixed_lift/superfoil_ft.npz",
        "manifest": "transonic_fixed_lift/manifest.json",
        "sha256": "428f1010678354521b411fbf160f94635bf6272682f43d2656621748bbbb8b57",
        "paper": "https://doi.org/10.2514/1.J061972",
        "method": "https://arxiv.org/pdf/2204.07934",
        "source": "https://huggingface.co/datasets/yunplus/SuperFoil",
        "conditions": {"mach": .76, "reynolds": 5_000_000, "nominal_thickness_chord": .095,
                       "cfd_cruise_cl": .80, "fit_cl": [.64, .72, .88, .96],
                       "test_cl": [.60, .68, .76, .84, .92, 1.00]},
        "reference": {"model": "pVAE with aerodynamic loss", "table": 2,
                      "case_mae_cd_all": .0008, "case_mae_cd_interpolation": .0003,
                      "case_mae_cl_all": .0148, "case_mae_cl_interpolation": .0070,
                      "flowfield_rmse_all": .0070, "flowfield_rmse_interpolation": .0048},
        "missing": ["Author Database I geometry assignment and source-linked test rows",
                    "Full author cohort and cruise flowfield priors",
                    "Pressure, temperature and velocity predictions for the specified field metric"],
    },
    "superfoil_vtdd": {
        "archive": "transonic/superfoil.npz", "manifest": "transonic/manifest.json",
        "sha256": "72b5073dbd6c2924750489e41c5e2647ab943d016a984d67ac450ff8364e53b7",
        "paper": "https://doi.org/10.1007/s00158-026-04259-0",
        "method": "https://arxiv.org/html/2601.21956v1",
        "source": "https://huggingface.co/datasets/yunplus/SuperFoil",
        "author_code": "https://github.com/YangYunjia/floGen",
        "author_training_rows": "https://huggingface.co/datasets/yunplus/SuperFoil/resolve/4618985a2ba6177c67dd620663db59233f066bc7/VT/VT-DD/traindataindex.txt",
        "author_training_rows_sha256": "efb6ac40bba5cf1e176a380161608bf7d16eaca281b6ef5e9597e2693deb315a",
        "conditions": {"mach": [.71, .72, .73, .74, .75, .76], "reynolds": 20_000_000,
                       "freestream_temperature_rankine": 580, "fixed_cl": .824, "cruise_mach": .73,
                       "cruise_alpha_deg_range": [1., 5.], "section_area_min_ratio": 1.,
                       "cruise_cm_delta_min": 0., "thickness_at_x_over_c": .15,
                       "thickness_ratio_strict_min_eq_11": .9},
        "reference": {"prediction_model": "GS-ED", "prediction_table": 1,
                      "test_cd_mae_drag_counts": 1.83, "test_mean_cd_mae_drag_counts": .96,
                      "optimization_table": 3, "runs": 5, "cfd_calls_ua_dbo": 1696,
                      "cfd_calls_full_optimization": 9984, "reference_cases": ["A1", "A2", "A3"],
                      "ua_dbo_final_best_mean_reduction_drag_counts": [28.9, 22.8, 87.7],
                      "full_cfd_best_reduction_drag_counts": [33.5, 23.4, 91.5],
                      "drag_count": .0001},
        "missing": ["Exact six-Mach raw CFD rows for 29 of 226 publisher test geometries",
                    "Same-case 2D CFL3D/SST baseline and candidate polars at the six Mach numbers",
                    "Author geometry and constraints for RAE2822 and both scaled variants"],
    },
    "ham2d": {
        "archive": "subsonic/ham2d_transition.npz", "manifest": "subsonic/ham2d_transition.manifest.json",
        "sha256": "01779c345344c9a9b5499b4456b422d106df3fba4bb6c9242718d5b6631a3eaf",
        "paper": "https://doi.org/10.36688/ewtec-2025-879",
        "method": "https://arxiv.org/html/2504.15993v2",
        "source": "https://doi.org/10.25984/2222586",
        "author_code": "https://github.com/NatLabRockies/windAI_bench/blob/main/airfoil_2k/explore_airfoil_2k_data.ipynb",
        "conditions": {"mach": .10, "reynolds": 3_000_000, "alpha_deg": list(range(-4, 21)),
                       "cfd_branch": "turbulence", "train_geometry_counts": [5, 20, 55, 150],
                       "unseen_validation_geometries": 60},
        "reference": {"field_metrics": "RMSE of normalized rho, streamwise and normal momentum, energy and vorticity",
                      "force_metric": "Panel-method lift coefficient RMSE against HAM2D",
                      "force_figures": [3, 4], "field_tables": [1, 2, 3, 4]},
        "missing": ["Turbulence-branch rows and nodal CFD targets, while local archive is transition scalar data",
                    "Authors' exact training and 60-geometry validation IDs and the panel postprocessor"],
    },
    "pointnet_cfd": {
        "paper": "https://doi.org/10.1063/5.0033376",
        "method": "https://geometry.stanford.edu/projects/cfd_pointnet/",
        "author_code": "https://github.com/Ali-Stanford/PointNetCFD",
        "conditions": {"flow": "incompressible steady laminar",
                       "training_geometry": "single cylinders with varied cross-section",
                       "out_of_distribution_airfoil_alpha_deg": [0., 30., -30.]},
        "reference": {"target": "pointwise velocity and pressure fields and their errors"},
        "missing": ["Matched laminar meshes, training cases and pointwise predictions",
                    "A-71 isolated-wing coefficients are a different observable and flow regime"],
    },
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=12)
def archive_facts(path: Path, expected: str, modified_ns: int, size: int) -> dict:
    matches = digest(path) == expected
    facts = {"archive_hash_matches": matches, "bytes": size}
    if not matches:
        return facts
    with np.load(path, allow_pickle=False) as archive:
        groups = archive["group_ids"]
        facts.update(rows=len(groups), geometry_groups=len(np.unique(groups)))
        if path.name == "superfoil.npz":
            lift = archive["outputs"][:, 0]
            facts["native_rows_within_0_001_of_paper_cl_0_824"] = int((np.abs(lift - .824) <= .001).sum())
            facts["publisher_cruise_cl_equals_0_824_rows"] = int(
                np.isclose(archive["published_reference_cl"], .824, atol=1e-10, rtol=0).sum())
    return facts


def status(state_dir: Path) -> dict:
    """Audit external benchmark eligibility without trusting result declarations."""
    lanes = {}
    for name, protocol in SOURCES.items():
        lane = dict(protocol)
        if relative := protocol.get("archive"):
            archive = WORK / relative
            lane["local_archive_path"] = str(archive)
            lane["local_manifest_path"] = str(WORK / protocol["manifest"])
            try:
                stat = archive.stat()
                lane.update(archive_facts(archive, protocol["sha256"], stat.st_mtime_ns, stat.st_size))
            except (OSError, ValueError, KeyError) as error:
                lane["local_archive_error"] = str(error)
        lane["eligible_for_direct_paper_claim"] = False
        lane["matched_paper_result_verified"] = False
        lanes[name] = lane
    from .airfoil_paper_vtdd import verified_prediction_status

    lanes["superfoil_vtdd"]["prediction_diagnostic"] = verified_prediction_status(Path(state_dir))
    success = any(lane["matched_paper_result_verified"] for lane in lanes.values())
    return {"protocol_version": VERSION, "status": "passed" if success else "missing_matched_evidence",
            "success": success, "passed": success,
            "reason": "The installed archives and A-71 native results do not close the author-specific test requirements.",
            "native_a71_metric": "3D wake-induced drag CDiw",
            "external_optimization_metric": "2D viscous and compressible section total drag CD",
            "source_registry_path": str(Path(state_dir) / "paper-sources.json"),
            "lanes": lanes}


def local_polar(alpha, lift, drag, queries):
    """Use bracketing anchors and a local quadratic only inside anchor support."""
    order = np.argsort(alpha)
    x, lift, drag = alpha[order], lift[order], drag[order]
    left = np.clip(np.searchsorted(x, queries) - 1, 0, len(x) - 2)
    fraction = (queries - x[left]) / (x[left + 1] - x[left])
    lift_at_query = lift[left] + fraction * (lift[left + 1] - lift[left])
    linear_drag = drag[left] + fraction * (drag[left + 1] - drag[left])
    smooth_drag = linear_drag.copy()
    for i, (query, index) in enumerate(zip(queries, left, strict=True)):
        if x[0] <= query <= x[-1]:
            first = np.clip(index - (query - x[index] < x[index + 1] - query), 0, len(x) - 3)
            window = slice(first, first + 3)
            smooth_drag[i] = np.polynomial.Polynomial.fit(x[window], drag[window], 2)(query)
    return lift_at_query, linear_drag, smooth_drag


def replay_ft() -> dict:
    """Measure prior-assisted scalar curve fits on pinned, held-lift source cases."""
    rule = SOURCES["superfoil_ft"]
    source = WORK / rule["archive"]
    if digest(source) != rule["sha256"]:
        raise ValueError("SuperFoil FT archive digest mismatch")
    with np.load(source, allow_pickle=False) as archive:
        groups, order = np.unique(archive["group_ids"], return_inverse=True)
        ratings, coefficients = archive["conditions"][:, 2], archive["outputs"]
    settings = rule["conditions"]
    known_lift = [*settings["fit_cl"], settings["cfd_cruise_cl"]]
    expected_lifts = sorted(known_lift + settings["test_cl"])
    known = np.isin(expected_lifts, known_lift)
    interpolation = np.array([.64 <= lift <= .96 for lift in settings["test_cl"]])
    errors = {key: [] for key in ("global_linear", "global_quadratic_log_drag", "local_linear", "local_quadratic")}
    nonpositive = dict.fromkeys(errors, 0)
    for group in range(len(groups)):
        available = np.flatnonzero(order == group)
        rows = available[np.argsort(ratings[available])]
        if ratings[rows].tolist() != expected_lifts:
            raise ValueError(f"Incomplete fixed-lift case group {groups[group]}")
        lift, drag, alpha = coefficients[rows].T
        # Only source CFD angle is used from the evaluation rows, as in the paper.
        input_alpha = alpha[known]
        if len(np.unique(input_alpha)) != len(input_alpha) or not np.isfinite(coefficients[rows]).all():
            raise ValueError(f"Invalid CFD inputs for {groups[group]}")
        query = alpha[~known]
        lift_fit = np.polynomial.Polynomial.fit(input_alpha, lift[known], 1)(query)
        lift_local, drag_local, drag_local_quadratic = local_polar(input_alpha, lift[known], drag[known], query)
        for name, (fit_lift, fit_drag) in {
            "global_linear": (lift_fit, np.polynomial.Polynomial.fit(input_alpha, drag[known], 1)(query)),
            "global_quadratic_log_drag": (lift_fit, np.exp(np.polynomial.Polynomial.fit(
                input_alpha, np.log(drag[known]), 2)(query))),
            "local_linear": (lift_local, drag_local),
            "local_quadratic": (lift_local, drag_local_quadratic),
        }.items():
            nonpositive[name] += int((fit_drag <= 0).sum())
            errors[name].append(np.column_stack((fit_lift - lift[~known], fit_drag - drag[~known])))
    scores = {}
    for name, error in errors.items():
        values = np.asarray(error)
        all_mae = np.abs(values).mean(axis=(0, 1))
        in_range_mae = np.abs(values[:, interpolation]).mean(axis=(0, 1))
        scores[name] = {
            "all_mean_absolute_error": dict(zip(("cl", "cd"), all_mae.tolist(), strict=True)),
            "interpolation_mean_absolute_error": dict(zip(("cl", "cd"), in_range_mae.tolist(), strict=True)),
            "nonpositive_drag_predictions": nonpositive[name],
        }
    return {"comparison_scope": "Scalar archive replay on local SuperFoil FT geometry subset",
            "eligible_for_direct_paper_claim": False, "archive_sha256": rule["sha256"],
            "geometry_groups": len(groups), "held_lift_rows": len(groups) * len(settings["test_cl"]),
            "known_achieved_coefficients_at_cl": sorted(known_lift), "held_lift_targets": settings["test_cl"],
            "metrics": scores,
            "factor_difference": "These fits receive five same-geometry scalar anchors. The authors' pVAE receives an evaluated cruise flowfield and learns across its own geometry cohort."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "continuous")
    parser.add_argument("--replay-ft", action="store_true")
    args = parser.parse_args()
    result = status(args.output)
    save(args.output / "paper-sources.json", result)
    if args.replay_ft:
        save(args.output / "superfoil-ft-scalar-replay.json", replay_ft())
    print(result["status"], flush=True)


if __name__ == "__main__":
    main()
