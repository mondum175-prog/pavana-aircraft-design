"""Command line entry point. Run --help for reproducible studies."""
import argparse
from importlib import import_module
import json
import re
import shutil
import sys
from pathlib import Path
from ps.core import ROOT,LEGACY,PROJECT,VSP,read,save,digest,legacy,utc
from ps.geometry import FAMILIES,build
from ps.evaluation import evaluate,Budget
from ps.experiments import pilot,sensitivity,targeted,write_dataset
from ps.learning import smoke,held_out,require_aircraft_training
from ps.environments import TrainingBlocked

def safe_name(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',value):
        raise argparse.ArgumentTypeError('Use letters, digits, underscores and hyphens')
    return value

def check():
    import importlib.metadata
    paths={'vspscript':VSP/'vspscript.exe','vspaero':VSP/'vspaero.exe',
           'legacy':LEGACY/'config.json','airfoil':PROJECT/'02_Data_and_Sources/airfoil/sc20412_selig.dat'}
    out={'time':utc(),'python':sys.version,'executable':sys.executable,
         'dependencies':{n:importlib.metadata.version(n) for n in ('numpy','matplotlib','cma')},
         'paths':{n:{'path':str(p),'exists':p.is_file(),'sha256':digest(p) if p.is_file() else None} for n,p in paths.items()},
         'free_disk_gib':shutil.disk_usage(ROOT).free/1024**3,
         'physical_training':'BLOCKED by missing validated reference and mandatory requirements'}
    save(ROOT/'artifacts/prerequisites.json',out)
    return out

def main():
    if sys.argv[1:2] == ["qwen-rl"]:
        from qwen_rl.cli import main as qwen_rl_main
        return qwen_rl_main(sys.argv[2:])
    if sys.argv[1:2] == ["flow-rom"]:
        from integrations.flow_rom_benchmark import main as flow_rom_main
        return flow_rom_main(sys.argv[2:])
    if sys.argv[1:2] == ["auxiliary-drag-train"]:
        from integrations.auxiliary_drag_training import main as auxiliary_main
        return auxiliary_main(sys.argv[2:])
    if sys.argv[1:2] == ["airfoil"]:
        if sys.argv[2:3] in (["predict"], ["propose"]) and any(
            value == "--dataset" or value.startswith("--dataset=") for value in sys.argv[3:]
        ):
            from integrations.gs_ed_selected import main as selected_main
            return selected_main(sys.argv[2:])
        from integrations.airfoil_tandem import main as airfoil_main
        return airfoil_main(sys.argv[2:])
    if sys.argv[1:2] == ["airfoil-separation"]:
        from integrations.airfoil_separation import main as separation_main
        return separation_main(sys.argv[2:])
    if sys.argv[1:2] == ["viscous-airfoil-research"]:
        from integrations.airfoil_viscous_research import main as viscous_main
        return viscous_main(sys.argv[2:])
    if sys.argv[1:2] == ["gs-ed"]:
        if sys.argv[2:3] in (["predict"], ["propose"]):
            from integrations.gs_ed_selected import main as selected_main
            return selected_main(sys.argv[2:])
        from integrations.gs_ed_fivefold import main as gs_ed_main
        return gs_ed_main(sys.argv[2:])
    if sys.argv[1:2] == ["windai"]:
        stages = {"acquire": "windai_turbulent_source", "compare": "windai_polar_benchmark"}
        windai_parser = argparse.ArgumentParser(prog="run.py windai", description="Wind AI Bench replication studies")
        windai_parser.add_argument("stage", choices=stages)
        stage = windai_parser.parse_args(sys.argv[2:3]).stage
        return import_module(f"integrations.{stages[stage]}").main(sys.argv[3:])
    if sys.argv[1:2] == ["wing-3d"]:
        stages = {
            "ingest": "wing_3d_ingest",
            "native-archive": "vspaero_wing_tandem_bridge",
            "merge-native": "wing_tandem_merge",
            "train": "wing_tandem_train",
            "replay": "wing_tandem_replay",
        }
        wing_parser = argparse.ArgumentParser(prog="run.py wing-3d", description="3D wing tandem workflow")
        wing_parser.add_argument("stage", choices=stages)
        stage = wing_parser.parse_args(sys.argv[2:3]).stage
        return import_module(f"integrations.{stages[stage]}").main(sys.argv[3:])
    parser=argparse.ArgumentParser(
        description=__doc__,
        epilog="Use run.py airfoil, run.py windai, or run.py wing-3d with --help for research workflows.",
    )
    parser.add_argument('command',choices=['check','baselines','evaluate','sensitivity','pilot','targeted','train-design','train-scheduling','train-catalog','non-rl','held-out','reference','mesh-check','report','environmental-report','review-run'])
    parser.add_argument('--mission',type=Path,default=ROOT/'configs/mission.json')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/pilot.json')
    parser.add_argument('--family',choices=list(FAMILIES))
    parser.add_argument('--params',type=Path,help='JSON object containing geometry parameter overrides')
    parser.add_argument('--parent',type=Path,help='Verified feasible evaluation JSON for targeted studies')
    parser.add_argument('--name',type=safe_name,default='study_v2')
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--calls',type=int)
    parser.add_argument('--level',choices=['screen','native','full'],default='full')
    parser.add_argument('--software-smoke',action='store_true',help='Explicitly select synthetic software fixtures, excluded from aircraft evidence')
    parser.add_argument('--episodes',type=int,help='Episodes per seed (24 for software smoke, 12000 for catalog)')
    parser.add_argument('--catalog',type=Path,help='Sourced aircraft snapshot for geometry pretraining')
    parser.add_argument('--environmental-input',type=Path,help='Versioned evidence for environmental-report')
    parser.add_argument('--run-id',help='Saved aircraft evaluation ID or its 20-character archive prefix')
    parser.add_argument('--baseline-run-id',help='Saved baseline evaluation ID for Qwen comparisons')
    parser.add_argument('--qwen-model',choices=['standard','abliterated'],help='Select the local Qwen review model')
    parser.add_argument('--no-qwen',action='store_true',help='Skip automatic advisory review for this command')
    parser.add_argument('--refresh-review',action='store_true',help='Ask Qwen again even if this review was already saved')
    args=parser.parse_args()
    if args.command=='review-run':
        from integrations.qwen_review import ReviewError, review_run
        if not args.run_id:
            parser.error('--run-id required')
        try:
            receipt=review_run(args.run_id,args.baseline_run_id,args.qwen_model,args.refresh_review)
        except (OSError,ReviewError) as exc:
            parser.error(str(exc))
        print(json.dumps(receipt,indent=2))
        if receipt['status']!='reviewed':
            raise SystemExit(3)
        return
    if args.command=='check':
        print(json.dumps(check(),indent=2))
        return
    if args.command=='report':
        from ps.reporting import report
        print(report(args.name))
        return
    if args.command=='environmental-report':
        from ps.environmental_reporting import INPUT, environmental_report
        report_path, data_path=environmental_report(args.name,args.environmental_input or INPUT)
        print(report_path)
        print(data_path)
        return
    if args.command=='train-catalog':
        from ps.catalog_learning import SNAPSHOT, train_catalog
        output,result=train_catalog(args.catalog or SNAPSHOT,
                                    args.episodes if args.episodes is not None else 12000,args.name)
        print(json.dumps({'checkpoint':str(output),'eligible_rows':result['eligible_rows'],
                          'catalog_rows':result['catalog_rows'],'held_out':result['held_out'],
                          'validation_preference':result['validation_preference']},indent=2))
        return
    if args.command in ('train-design','train-scheduling','non-rl','held-out'):
        kinds=['design'] if args.command=='train-design' else ['schedule'] if args.command=='train-scheduling' else ['design','schedule']
        if not args.software_smoke:
            require_aircraft_training(kinds[0])
        for kind in kinds:
            out=held_out(kind) if args.command=='held-out' else smoke(kind,args.episodes if args.episodes is not None else 24)
            print(kind,out['classification'],len(out['records']),'seeds')
        return
    config=read(args.config)
    seconds=args.seconds if args.seconds is not None else config['wall_time_s']
    calls=args.calls if args.calls is not None else config['max_native_aero_calls']
    if seconds<=0 or calls<0:
        parser.error('Positive time budget and nonnegative native call budget required')
    budget=Budget(seconds,calls,config['per_native_call_s'])
    mission=read(args.mission)
    families=[args.family] if args.family else list(FAMILIES)
    legacy()
    from continuous import process_lock
    completed=[]
    # One native research worker. The preserved legacy campaign must stay paused.
    with process_lock(ROOT/'artifacts/native-worker.lock'):
        if args.command=='baselines':
            from ps.audit import mesh_audit
            for family in families:
                folder=ROOT/'artifacts'/args.name/family
                model=build(family,{},folder)
                mesh_audit(model,folder/'mesh_audit.json')
                print(family,model['model'],flush=True)
        elif args.command=='pilot':
            completed=pilot(mission,config,budget,args.name,families)
        elif args.command=='reference':
            from ps.reference import reference
            print(json.dumps(reference(),indent=2))
        elif args.command=='mesh-check':
            from ps.diagnostics import mesh_check
            result=mesh_check(mission,budget)
            print(result['blocker'])
        elif args.command=='evaluate':
            if not args.family:
                parser.error('--family required')
            result=evaluate(args.family,read(args.params) if args.params else {},mission,budget,args.level,experiment=args.name,refine=args.level=='full')
            completed.append(result)
            write_dataset(args.name,[result])
            print(result['status'],result['attempt'])
        else:
            results=[]
            for family in families:
                if args.command=='targeted':
                    if not args.parent:
                        parser.error('--parent required')
                    plan=[('targeted',p) for p in targeted(family,read(args.parent))]
                else:
                    plan=list(sensitivity(family))
                for i,(variable,p) in enumerate(plan):
                    results.append(evaluate(family,p,mission,budget,'screen' if args.command=='sensitivity' else args.level,
                                            experiment=f'{args.name}-{variable}-{i:03d}'))
                    write_dataset(args.name,results)
                print(family,len(results),'cumulative evaluations',flush=True)
            if args.command=='targeted':
                completed=results
    if completed and not args.no_qwen:
        from integrations.qwen_review import CONFIG, baseline_for, find_run, review_record
        try:
            settings=read(CONFIG)
            if not settings['enabled']:
                return
            model=args.qwen_model or settings['default_model']
            explicit_baseline=find_run(args.baseline_run_id) if args.baseline_run_id else None
        except (ValueError,OSError,KeyError) as exc:
            print(f'Qwen review deferred: {exc}',file=sys.stderr)
            return
        # The native lock and evaluation budget are finished before any network wait.
        for record in completed:
            try:
                baseline=explicit_baseline if explicit_baseline is not None else baseline_for(record)
                receipt=review_record(record,baseline,model,refresh=args.refresh_review)
                print(f"Qwen {receipt['status']} {record['evaluation_id']} {receipt['receipt']}",flush=True)
            except (ValueError,OSError,KeyError) as exc:
                print(f"Qwen review deferred for {record['evaluation_id']}: {exc}",file=sys.stderr)

if __name__=='__main__':
    try:
        main()
    except TrainingBlocked as exc:
        print('TRAINING BLOCKED: '+str(exc),file=sys.stderr)
        sys.exit(2)
