"""Reevaluate the exact archived MkII A reference without modifying its inputs."""
import time
from .core import ROOT,LEGACY,read,save,digest,legacy

def reference():
    legacy()
    from verification.pipeline import _source,evaluate
    source_path,candidate=_source(LEGACY/'campaigns/configs17_unlimited','A-000')
    cfg=read(LEGACY/'config.json')
    inputs=read(LEGACY/'inputs/v3_study_inputs.json')['A']
    folder=ROOT/'artifacts/reference'/str(time.time_ns())
    result=evaluate(cfg,'A-000',candidate,folder,inputs,read(LEGACY/'requirements.v3.json'),digest(source_path))
    previous_root=LEGACY/'verification_runs/v3_all51'
    record=read(previous_root/'checkpoint.json')['completed']['A-000']
    for relative,checksum in record['artifacts'].items():
        path=(previous_root/relative).resolve()
        if not path.is_relative_to(previous_root.resolve()) or digest(path)!=checksum:
            raise ValueError('Archived reference evidence changed: '+relative)
    archived=read(previous_root/record['result'])
    current=result['sections'].get('coupled',{}).get('mission')
    old=archived['sections'].get('coupled',{}).get('mission')
    out={'reference':'Historical MkII A-000, exact source identity; separate from PS-RL-B00 reconstruction',
         'source_path':str(source_path),'source_sha256':digest(source_path),
         'result_path':str(folder/'result.json'),'result_sha256':digest(folder/'result.json'),
         'method':'Fresh native wing-section sampling and coupled structural/mass/mission calculation using the checksum-verified archived coarse trimmed polar',
         'mission':current,'verified_feasible':False,'training_eligible':False,
         'regression_delta_burn_kg':current['burned_block_fuel_kg']-old['burned_block_fuel_kg'] if current and old else None,
         'archived_aerodynamic_verification':archived['sections'].get('aerodynamics'),
         'blockers':result['acceptance'],
         'physical_validation':'Unresolved. Same-method repeatability is not validation against independent aircraft measurements.'}
    save(ROOT/'data/reference.json',out)
    return out
