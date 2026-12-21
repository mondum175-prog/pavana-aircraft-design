"""Reproducible screening plans and a manifest-backed dataset."""
import csv
import json
import random
from .core import ROOT,read,save,code_hash
from .geometry import FAMILIES,schema,parameters,pilot_variables
from .evaluation import evaluate

def lhs(family,count,seed):
    if count<1:
        raise ValueError("Sample count must be positive")
    rng=random.Random(seed)
    rows=[{} for _ in range(count)]
    for name in pilot_variables(family):
        lo,hi,_=schema(family)[name]
        slots=list(range(count))
        rng.shuffle(slots)
        for row,slot in zip(rows,slots):
            row[name]=lo+(hi-lo)*(slot+rng.random())/count
    return rows

def sensitivity(family):
    for name in pilot_variables(family):
        lo,hi,default=schema(family)[name]
        for value in sorted(set([lo,(lo+default)/2,default,(hi+default)/2,hi])):
            yield name,{name:value}

def targeted(family,parent):
    if not parent.get("verified_feasible") or parent.get("family")!=family:
        raise ValueError("Targeted performance search needs a verified feasible parent of this family")
    base=parameters(family,parent["inputs"]["parameters"])
    for name in pilot_variables(family):
        lo,hi,_=schema(family)[name]
        for sign in (-1,1):
            value=max(lo,min(hi,base[name]+sign*.05*(hi-lo)))
            if value!=base[name]:
                yield {**base,name:value}

def split_for(family):
    # Whole family ancestry is held together. Held-out families test transfer,
    # so any future within-family surrogate needs a separate grouped region plan.
    return {"PS-RL-B04":"validation","PS-RL-B05":"test"}.get(family,"train")

def tabular(result):
    g=result.get("geometry") or {}
    aero=result.get("aero") or {}
    sizing=result.get("sizing") or {}
    mission=sizing.get("mission") or {}
    box=sizing.get("box") or {}
    loading=(sizing.get("coupled") or {}).get("loading",{})
    points=aero.get("points",[])
    trim=min(points,key=lambda p:abs((p.get("cl") or 0)-.35)) if points else {}
    return {
        "evaluation_id":result["evaluation_id"],"design_id":result["design_id"],"parent_id":result["parent_id"],
        "family":result["family"],"split":split_for(result["family"]),"fidelity":result["fidelity"],"status":result["status"],
        "geometry_sha256":g.get("model_sha256"),"parameter_sha256":g.get("parameter_sha256"),
        "code_revision":result["inputs"]["code"],"solver_version":"OpenVSP 3.51.1 / VSPAERO build fingerprint",
        "solver_sha256":result["inputs"]["solver"]["vspaero.exe"],"mission_version":result["inputs"]["mission"]["version"],
        "seed":result["inputs"]["seed"],"experiment":result["inputs"]["experiment"],
        "parameters_si_json":json.dumps(result["inputs"]["parameters"],sort_keys=True),
        "mach":result["inputs"]["mission"]["mach"],"altitude_m":result["inputs"]["mission"]["altitude_m"],
        "sref_m2":g.get("reference",{}).get("Sref_m2"),"span_m":g.get("reference",{}).get("span_m"),
        "native_span_m":g['native_bounds_m'][1][1]-g['native_bounds_m'][0][1] if g else None,
        "span_screen_pass":g['native_bounds_m'][1][1]-g['native_bounds_m'][0][1]<=result['inputs']['mission']['span_limit_m']+1e-6 if g else None,
        "wetted_area_m2":g.get("wetted_area_m2"),"cl":trim.get("cl"),"cdiw":trim.get("cdiw"),"cd_total_est":trim.get("cd_total"),
        "ld_est":trim.get("ld"),"alpha_deg":trim.get("alpha_deg"),"control_deg":trim.get("incidence_deg"),
        "cg_x_m":trim.get("cg_x_m"),"cg_percent_mac":trim.get("cg_percent_mac"),"trim_cm_residual":trim.get("pitch_residual"),
        "static_margin_est":aero.get("stability",{}).get("static_margin_fraction_mac"),
        "history_pass":trim.get("history_accepted"),"box_sample_clearance_m":sizing.get("minimum_sampled_clearance_m"),
        "tank_volume_m3_est":box.get("usable_wing_fuel_m3_estimated"),"fuel_shortfall_kg_est":loading.get("shortfall_kg"),
        "burned_block_kg_est":mission.get("burned_block_fuel_kg"),"fuel_kg_per_tonne_km_est":mission.get("kg_fuel_per_tonne_km"),
        "oew_kg_est":mission.get("oew_kg"),"takeoff_kg_est":mission.get("takeoff_mass_kg"),"reserve_kg_est":mission.get("carried_reserve_fuel_kg"),
        "verified_feasible":result["verified_feasible"],"training_eligible":result["training_eligible"],"reward":result["reward"],
        "solver_calls":result["solver_calls"],"runtime_s":result["runtime_s"],"rejection_reason":result["error"] or aero.get("reason"),
        "geometry_path":g.get("model"),"result_path":result["attempt"]+"/evaluation.json"}

def write_dataset(name,results):
    path=ROOT/"data"/name
    rows=[tabular(r) for r in results]
    save(path.with_suffix(".json"),rows)
    if rows:
        temporary=path.with_suffix(".csv.tmp")
        with temporary.open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path.with_suffix(".csv"))
    return rows

def pilot(mission,config,budget,name,families=None):
    families=families or list(FAMILIES)
    plan=[]
    for family in families:
        plan.append((family,{}, "full","baseline",None))
    samples=config["samples_per_family"]
    for family in families:
        for i,p in enumerate(lhs(family,samples,config["seed"])):
            level="native" if family in ("PS-RL-B00","PS-RL-B01") and i<config["native_samples_per_conventional_family"] else "screen"
            plan.append((family,p,level,f"lhs-{i:03d}",config["seed"]))
    manifest=ROOT/"data"/(name+"_plan.json")
    payload={"mission":mission,"config":config,"plan":plan,"code_revision":code_hash()}
    if manifest.exists() and json.loads(json.dumps(payload))!=read(manifest):
        raise ValueError("Use a new pilot name after changing inputs")
    save(manifest,payload)
    results=[]
    for i,(family,p,level,label,seed) in enumerate(plan,1):
        result=evaluate(family,p,mission,budget,level,seed,label,refine=label=="baseline" and family=="PS-RL-B00")
        results.append(result)
        if i<=6 or i%10==0:
            print(f"{i}/{len(plan)} {family} {label}: {result['status']}",flush=True)
        write_dataset(name,results)
    return results
