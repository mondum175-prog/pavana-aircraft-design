"""Generate a report from saved evidence, without treating missing metrics as zero."""
from collections import Counter
from pathlib import Path
from .core import ROOT,read,save,utc,digest,code_hash
from .geometry import FAMILIES
from .plots import all_plots

def report(name='initial_corrected'):
    source=ROOT/'data'/(name+'.json')
    if not source.exists():
        raise ValueError('Dataset does not exist: '+str(source))
    rows=read(source)
    all_plots(name)
    summary={'generated_utc':utc(),'dataset':str(source),'dataset_sha256':digest(source),
             'records':len(rows),'statuses':dict(Counter(r['status'] for r in rows)),
             'native_analysis_calls':sum(r['solver_calls'] for r in rows),
             'summed_evaluation_runtime_s':sum(r['runtime_s'] for r in rows),
             'verified_feasible':sum(r['verified_feasible'] for r in rows),
             'training_eligible':sum(r['training_eligible'] for r in rows),'code_revision':code_hash()}
    out=ROOT/'artifacts/reports'
    out.mkdir(parents=True,exist_ok=True)
    save(out/(name+'.json'),summary)
    lines=['# Pristine Skies research pipeline — initial measured results','',
           f"Generated {summary['generated_utc']} from `{source.name}`.",'',
           '**No aircraft is verified feasible and no aircraft fuel-efficiency improvement is established.**',
           'Six native parametric families were generated. The software environments, policy-gradient smoke tests, random search and CMA-ES execute. Aircraft training remains explicitly blocked by missing physical evidence and a verified reference.','',
           f"The pilot contains {len(rows)} records, {summary['native_analysis_calls']} native aerodynamic analysis calls and {summary['summed_evaluation_runtime_s']:.1f} seconds of summed evaluation time. The remaining cases are geometry screens, not VSPAERO solutions. Completed study means the requested diagnostic finished, not that the aircraft passed.",'',
           '| Family | Pilot records | Native calls | Baseline aerodynamic outcome |',
           '|---|---:|---:|---|']
    for f in FAMILIES:
        subset=[r for r in rows if r['family']==f]
        baseline=next((r for r in subset if r['experiment']=='baseline'),{})
        lines.append(f"| {f} {FAMILIES[f]} | {len(subset)} | {sum(r['solver_calls'] for r in subset)} | {baseline.get('rejection_reason','No baseline in this dataset')} |")
    lines+=['','## Geometry and experiment evidence','',
        'The corrected baseline models are in `artifacts/baselines_v2/`. Each contains editable `.vsp3`, raw STL, a native CompGeom table, geometry metadata and welded-edge topology diagnostics. Four-view figures include a perspective view. Native topology contains disconnected components and shared-root duplicate faces. Overlap does not establish a conformal structural union. No family has completed intersection, cabin, landing-gear, pylon, control installation or structural-joint verification.',
        '','The original pilot used a faulty wetted-area export sequence that included a duplicate mesh in CompGeom. Its raw files remain preserved. `initial_corrected` replaces only the area field using a fresh CompGeom calculation on each checksum-verified pure CAD model. Every row links to the correction evidence. Aerodynamic inputs and results are unchanged.',
        '','The pilot uses 32 stratified Latin-hypercube variants per family. B00 and B01 have two native variant attempts each. The other variants are geometry-only screens. The native baseline diagnostics include all modeled lifting surfaces in one interaction solve. Body/thrust moments, viscous separation and Mach 0.78 shock losses remain unresolved. B05 aerodynamics is withheld pending a demonstrated closed-ring/internal-flow/wake method.',
        '','The separate `sensitivity_v2` dataset contains six variables × five values × six families. These 180 geometry screens measure geometric response only. Performance sensitivities and targeted feasible search remain blocked. Family ancestry stays within one split. B04 is validation and B05 is test. No surrogate is fitted.']
    refpath=ROOT/'data/reference.json'
    if refpath.exists():
        ref=read(refpath)
        m=ref['mission']
        result=read(ref['result_path'])
        loading=result['sections']['coupled']['loading']
        lines+=['','## Exact archived conventional reference','',
            'A-000 was reevaluated with fresh native section sampling, fitted contained wing boxes and coupled mass/mission closure using its checksum-verified archived coarse trimmed polar. This reference is separate from the newly reconstructed PS-RL-B00.',
            '',f"Estimated burned block fuel is **{m['burned_block_fuel_kg']:,.1f} kg**, takeoff mass **{m['takeoff_mass_kg']:,.1f} kg**, and carried usable reserves **{m['carried_reserve_fuel_kg']:,.1f} kg**. The replay changed burned fuel by {ref['regression_delta_burn_kg']:.6f} kg.",
            '',f"Required loaded usable fuel is {loading['required_kg']:,.1f} kg against {loading['capacity_kg']:,.1f} kg estimated capacity, a **{loading['shortfall_kg']:,.1f} kg shortfall**. The archived finer-mesh check failed. Its estimated arrival mass is not a declared MLW.",
            '','This calculation demonstrates repeatability and mission accounting. It does not supply an independently validated conventional aerodynamic benchmark. Suitable matched wind-tunnel/flight or validated CFD data are still required.',
            '','![Fuel capacity](../figures/reference_capacity.png)']
    meshpath=ROOT/'data/mesh_check.json'
    if meshpath.exists():
        mesh=read(meshpath)
        p=mesh['points']
        delta=abs(p[-1]['cdiw']-p[-2]['cdiw'])/abs(p[-1]['cdiw']) if len(p)>1 else None
        lines+=['','## Numerical validation','',
                f"The conventional model was directly rerun at alpha 2° and tail incidence 0° on three meshes. All histories accepted: {mesh['all_histories_accepted']}. These points are untrimmed. Finest-pair induced-drag change: {100*delta:.2f}% against the provisional 1% diagnostic screen. A converged trimmed polar remains unavailable.",
                '','![Mesh refinement](../figures/mesh_refinement.png)']
    lines+=['','## RL software evidence','',
        'Both environments ran 24 training episodes for seeds 11, 23 and 37. Design actions are bounded geometry increments. Scheduling actions command a delayed pump between two symmetric tank groups. Fuel conservation, capacities, unusable fuel, reserve retention, pump cost, evolving CG and post-burn feasibility are checked. The scheduling fixture represents eight cruise steps, not the complete aircraft mission.',
        '','REINFORCE is a small continuous-action NumPy policy-gradient implementation chosen to exercise the interfaces with limited dependencies. Design comparisons use random search and CMA-ES with the same training model-call budget. Scheduling comparisons use no-transfer and deterministic control policies. Held-out fixture conditions are evaluated separately using saved weights. These results test software only and are excluded from aircraft datasets and rankings. No claim of RL superiority follows from this smoke test.']
    for kind in ('design','schedule'):
        path=ROOT/'artifacts/software_smoke'/(kind+'.json')
        if path.exists():
            r=read(path)
            lines+=['',f"### {kind.title()} fixture",'',
                    '| Seed | Training model calls | Held-out reward |','|---|---:|---:|']
            for row in r['records']:
                lines.append(f"| {row['seed']} | {row['training_calls']} | {row['heldout_reward']:.6f} |")
            lines+=['',f'![{kind} fixture comparison](../figures/{kind}_learning.png)']
    lines+=['','## Acceptance blockers and next calculation','',
        'The controlling mission retains 180 passengers, 18,000 kg payload, 3,000 nmi, Mach 0.78, 35,000 ft, a provisional 18,000 kg burned block objective and 42 m maximum span. Taxi and destination trip enter burned block. Reserves remain carried mass. The versioned configuration also records the 2,000 m takeoff / 1,800 m landing field limits, dry sea-level ISA airport, wet and hot/high sensitivity cases, and 30-year / 60,000-cycle / 90,000-hour objectives.',
        '','MLW, validated installed engine maps, CLmax/stall and high-lift data, operational trajectories and brakes, configuration-specific control/static/dynamic stability criteria, complete structures and joints, aeroelasticity/flutter, fatigue/damage tolerance/inspection evidence, payload packaging and quantitative model-discrepancy bounds remain unresolved. The preliminary main-wing beam calculation cannot verify these. Other families do not yet have complete nonwing mass ledgers or tank maps. False/unknown mandatory evidence cannot enable aircraft reward.',
        '','The next numerical calculation is a repaired conventional full-aircraft trim sweep with wake and mesh refinement at the same lift and CG, followed by comparison with an independent matched reference. A complete aircraft fuel claim additionally requires the missing propulsion, mass, tank, load-case and operational evidence. More random configurations alone cannot remove those blockers.',
        '','Unsupported plots are explicitly absent. There is no verified Pareto front, new trimmed complete-aircraft polar, validated mission fuel ranking, or physical CG envelope to plot. The archived reference and synthetic scheduling graphics retain their distinct labels.',
        '','See `README.md` for exact commands, `INVENTORY.md` for recovered inputs and limitations, and `configs/` for versioned assumptions. The earlier unlimited MkII A/B/C campaign remains checkpointed. This six-family pilot followed the newer explicit compute-budget requirement.']
    path=out/(name+'.md')
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return path
