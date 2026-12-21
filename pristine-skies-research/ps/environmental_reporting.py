"""Report reference emissions and noise without changing acceptance criteria."""

import math
from pathlib import Path

from .core import ROOT, digest, finite, read, save


INPUT = ROOT / "data" / "environmental_reference_inputs.json"
BENCHMARK = ROOT.parent / "Pristine_Skies_Benchmark"
CATALOG = ROOT / "data" / "aircraft_catalog_521.json"


def catalog_index(document):
    schema = document["columns"]
    rows = [dict(zip(schema, row)) for row in document["rows"]]
    result = {}
    for row in rows:
        code = row["icao"]
        if not code or "/" in code:
            continue
        if code in result:
            raise ValueError(f"Duplicate catalog aircraft designator {code}")
        result[code] = row
    return result


def mission_co2(record, mission, factor):
    taxi = finite(mission["taxi_fuel_kg"], "taxi fuel", positive=True)
    passengers = finite(mission["passengers"], "passengers", positive=True)
    distance = finite(mission["destination"]["range_nmi"], "mission range", positive=True)
    cases = {}
    for case in ("nominal", "adverse"):
        row = record[case]
        burn = finite(row["burned_block_fuel_kg"], "block fuel", positive=True)
        trip = finite(row["destination_trip_fuel_kg"], "trip fuel", positive=True)
        reserves = finite(row["carried_reserve_fuel_kg"], "carried reserve", positive=True)
        if not math.isclose(taxi + trip, burn, abs_tol=0.01, rel_tol=0.0):
            raise ValueError("Burned block fuel and recorded taxi plus trip differ")
        co2 = burn * factor
        cases[case] = {
            "classification": "modeled_direct_combustion_co2",
            "block_fuel_burned_kg": burn,
            "carried_reserves_kg": reserves,
            "co2_kg": co2,
            "co2_g_per_passenger_nmi": 1000 * co2 / (passengers * distance),
            "dispatch_screen_pass": row["dispatch_screen_pass"] is True,
            "dispatch_margins_kg": row["dispatch_margins_kg"],
        }
    return cases


def lto(record, engines):
    if not isinstance(engines, int) or isinstance(engines, bool) or engines < 1:
        raise ValueError("A positive integer engine count is required")
    times = {"takeoff": (0.7, 100), "climb_out": (2.2, 85), "approach": (4.0, 30), "idle": (26.0, 7)}
    modes = {}
    for mode in record["modes"]:
        name = mode["mode"]
        if name in modes or times.get(name) != (mode["minutes"], mode["rated_thrust_pct"]):
            raise ValueError("Invalid ICAO reference cycle operating mode")
        flow = finite(mode["fuel_flow_kg_s_per_engine"], "LTO fuel flow", positive=True)
        index = finite(mode["nox_emission_index_g_kg_fuel"], "NOx emission index")
        if index < 0:
            raise ValueError("Negative NOx emission index")
        fuel = flow * mode["minutes"] * 60
        modes[name] = {**mode, "fuel_kg_per_engine": fuel, "nox_g_per_engine": fuel * index}
    if modes.keys() != times.keys():
        raise ValueError("Incomplete ICAO reference cycle")
    fuel = math.fsum(mode["fuel_kg_per_engine"] for mode in modes.values())
    nox = math.fsum(mode["nox_g_per_engine"] for mode in modes.values())
    # The published total and the reconstruction should agree within source rounding.
    for calculated, reported in ((fuel, record["reported_fuel_kg_per_engine_cycle"]),
                                 (nox, record["reported_nox_g_per_engine_cycle"])):
        if not math.isclose(calculated, finite(reported, "published LTO total", positive=True), rel_tol=0.005):
            raise ValueError(f"Mode totals do not reproduce the published ICAO record {record['uid']}")
    return {
        **record,
        "classification": "certification_reference_cycle",
        "modes": list(modes.values()),
        "engine_count": engines,
        "calculated_fuel_kg_per_aircraft_cycle": fuel * engines,
        "calculated_nox_kg_per_aircraft_cycle": nox * engines / 1000,
    }


def environmental_report(name, input_path=INPUT):
    inputs = read(input_path)
    if inputs.get("format") != "pristine-skies-environmental-reference-input-v1":
        raise ValueError("Invalid environmental reference input format")
    comparison_path = BENCHMARK / "comparison.v1.json"
    results_path = BENCHMARK / "comparison_results.json"
    comparison = read(comparison_path)
    results = read(results_path)
    pinned_comparison = digest(comparison_path)
    if {pinned_comparison} != {inputs["comparison_input_sha256"], results["comparison_input_sha256"]}:
        raise ValueError("Environmental inputs or fuel results do not match the current comparator specification")
    catalog = catalog_index(read(CATALOG))
    factor = finite(inputs["sources"]["jet_a_co2"]["kg_co2_per_kg_fuel_burned"], "Jet-A CO2 factor", positive=True)
    references = {}
    for name_key, spec in comparison["comparators"].items():
        config = spec["configuration"]
        environmental = inputs["references"][name_key]
        results_row = results["references"][name_key]
        icao = config["icao"]
        if (
            results_row["configuration"] != config
            or environmental["icao"] != icao
            or environmental["certification_variant"] != config["variant"]
            or environmental["engine_reference"] != config["engine_reference"]
            or environmental["benchmark_takeoff_mass_kg"] != config["maximum_takeoff_mass_kg"]
            or environmental["engine_certification"]["matching_engine"] != config["engine_reference"].split()[-1]
        ):
            raise ValueError(f"Environmental comparator identity differs for {name_key}")
        airport = environmental["airport_planning"]
        references[name_key] = {
            "icao": icao,
            "variant": config["variant"],
            "engine_reference": config["engine_reference"],
            "catalog_row": catalog[icao]["row"],
            "airport_planning": airport,
            "fuel_comparison_eligible": results_row["eligible"] is True,
            "mission_combustion": mission_co2(results_row, comparison["mission"], factor),
            "standard_lto": lto(environmental["engine_certification"], airport["engine_count"]),
            "aircraft_noise_certification": environmental["aircraft_noise_certification"],
        }
    report = {
        "format": "pristine-skies-environmental-report-v1",
        "purpose": "Environmental reference reporting",
        "benchmark_sha256": digest(BENCHMARK / "benchmark.v1.json"),
        "comparison_input_sha256": pinned_comparison,
        "comparison_results_sha256": digest(results_path),
        "environmental_inputs_sha256": digest(input_path),
        "catalog_sha256": digest(CATALOG),
        "common_mission": comparison["mission"],
        "sources": inputs["sources"],
        "references": references,
        "nasa_era": inputs["nasa_era"],
        "synthetic_structural_fixture": inputs["synthetic_structural_fixture"],
        "A-71": {
            "status": "candidate_environmental_evidence_not_supplied",
            "verified_block_co2_kg": None,
            "installed_lto_nox_kg": None,
            "cruise_nox_kg": None,
            "certification_noise_epndb": None,
            "community_noise": None,
            "structural_lifecycle_verified": None,
        },
    }
    folder = ROOT / "artifacts" / "environmental"
    data_path = folder / (name + ".json")
    save(data_path, report)
    path = folder / (name + ".md")
    path.write_text(render(report, data_path), encoding="utf-8")
    return path, data_path


def noise_summary(noise):
    rows = noise["exact_rows"]
    if not rows:
        return "Unmatched"
    sets = []
    for point in ("lateral", "flyover", "approach"):
        values = sorted({row["levels_epndb"][point] for row in rows if row["levels_epndb"].get(point) is not None})
        sets.append(" / ".join(f"{v:.1f}" for v in values) or "—")
    return " · ".join(sets)


def render(report, data_path: Path):
    mission = report["common_mission"]
    lines = [
        "# Pristine Skies environmental reference report",
        "",
        f"The common comparison covers {mission['passengers']} passengers and "
        f"{mission['destination']['range_nmi']:,} nmi at Mach {mission['destination']['cruise_mach']:.2f} "
        f"and {mission['destination']['cruise_altitude_ft']:,} ft. "
        f"[Machine-readable results]({data_path.name})",
        "",
        "| Comparator | FAA designator and wingspan | Modeled direct block CO₂ (t) | "
        "Nominal dispatch screen | Reference LTO NOx (kg, two engines) | "
        "Certified lateral · flyover · approach (EPNdB) |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    for name, row in report["references"].items():
        airport = row["airport_planning"]
        combustion = row["mission_combustion"]["nominal"]
        lines.append(
            f"| {name.replace('_', ' ')} | {row['icao']} · {airport['wingspan_m']:.2f} m | "
            f"{combustion['co2_kg'] / 1000:.2f} | {'Pass' if combustion['dispatch_screen_pass'] else 'Fail'} | "
            f"{row['standard_lto']['calculated_nox_kg_per_aircraft_cycle']:.2f} | "
            f"{noise_summary(row['aircraft_noise_certification'])} |"
        )
    lines += [
        "",
        "- FAA geometry describes the airport-planning type configuration. Its reference weights and engine options can "
        "differ from the exact commercial comparison configuration. The JSON identifies the FAA row and the catalog row.",
        "- Direct block CO₂ uses 3.16 kg CO₂ per kg of Jet-A burned during taxi and the destination trip. "
        "The fuel basis is the modeled project mission. Carried unburned reserves enter the mass accounting.",
        "- LTO values use the four ICAO test modes. The JSON identifies the engine UID, per-mode fuel flow, "
        "NOx emission index, and reported totals. Cruise NOx and installed engine performance require separate evidence.",
        "- EASA noise figures describe certified configurations at three prescribed measuring points. Slashes show "
        "observed values across configurations, and the JSON preserves each three-point set. Applicability to the A321neo "
        "one-auxiliary-tank configuration is unresolved. Community exposure requires acoustic performance data, "
        "trajectories and traffic.",
        "- NASA ERA’s historical goals were 50% lower block fuel versus a 2005 best-in-class aircraft, "
        "75% lower certification LTO NOx versus CAEP/6, and 42 EPNdB cumulative below Stage 4. "
        "The later concept study estimated 39–49% block-fuel savings across its study aircraft. Its single-aisle reference "
        "used 160 passengers over 2,875 nmi.",
        "- The 300-row Kaggle structural table is a software fixture. Its pressure role is unspecified and the values are inconsistent "
        "with standard ambient pressure at the listed altitudes. Physical material allowables, fatigue and damage tolerance "
        "require separate evidence.",
        "",
        "A-71 environmental results are open pending candidate-bound mission, engine and noise evidence.",
        "",
        "## Sources",
        "",
        "- [FAA Aircraft Characteristics Database](https://www.faa.gov/airports/engineering/aircraft_char_database)",
        "- [ICAO CAEP databases](https://www.icao.int/environmental-protection/databases)",
        "- [ICAO engine databank hosted by EASA](https://www.easa.europa.eu/en/domains/environment/icao-aircraft-engine-emissions-databank)",
        "- [EASA aircraft certification noise](https://www.easa.europa.eu/en/domains/environment/easa-certification-noise-levels)",
        "- [ICAO CORSIA fuel factors](https://www.icao.int/sites/default/files/environmental-protection/CORSIA/CORSIA-FAQ.html)",
        "- [NASA ERA project](https://data.nasa.gov/dataset/environmentally-responsible-aviation-project), "
        "[NASA goals](https://ntrs.nasa.gov/citations/20140012638), and "
        "[NASA vehicle study](https://ntrs.nasa.gov/citations/20160007652)",
        "- [Kaggle Aerospace Structural Design Dataset](https://www.kaggle.com/datasets/ziya07/aerospace-structural-design-dataset)",
        "",
    ]
    return "\n".join(lines)
