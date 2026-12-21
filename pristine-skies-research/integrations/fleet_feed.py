"""Allowlisted live feed of committed concurrent fleet evidence."""
import contextlib, hashlib, importlib.util, json, math, re, sqlite3
from pathlib import Path

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def clean(value):
    value=str(value or '')
    return 'See retained local engineering evidence' if re.search(r'[A-Za-z]:[\\/]|/Users/|/home/|Traceback',value) else value[:400]
def finite(value):
    return value if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>0 else None

def folder_for(research_root, local_config):
    name=local_config.get('activeFleet')
    if not name:return None
    if not re.fullmatch('[A-Za-z0-9_-]+',name):raise ValueError('Invalid fleet run name')
    return Path(research_root).parent/'Pristine_Skies_Fleet/runs'/name

def progress(folder, alive):
    path=Path(folder)/'fleet.sqlite3'
    if not path.exists():return {'kind':'fleet','name':Path(folder).name,'state':'blocked','blocker':'Fleet database is not available','active':[]}
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=5)) as db:
        row=db.execute("SELECT value FROM meta WHERE name='live_status'").fetchone()
    if not row:return {'kind':'fleet','name':Path(folder).name,'state':'blocked','blocker':'Fleet status has not been committed','active':[]}
    r=json.loads(row[0]);state=r.get('status');blocker=r.get('blocker');confirmed=True
    if state in ('running','waiting_for_resources','waiting_for_disk') and alive(r.get('pid')) is not True:
        state='blocked';blocker='Fleet coordinator is no longer confirmed running; checkpoints retained.';confirmed=False
    active=[{'candidate':clean(x.get('job_id')),'family':clean(x.get('family')),
             'round':x.get('round'),'configuration':x.get('configuration'),
             'stage':clean(x.get('stage')),'updatedAt':x.get('updated_utc')}
            for x in (r.get('active',[]) if confirmed else [])]
    catalog=[{'id':clean(x.get('id')),'name':clean(x.get('name')),'role':clean(x.get('role')),
              'enabled':x.get('enabled') is True,'blocker':clean(x.get('blocker')),
              'aliasOf':clean(x.get('alias_of')) or None,'maxConfigurations':x.get('max_configurations')}
             for x in r.get('catalog',[])]
    return {'kind':'fleet','name':Path(folder).name,'state':clean(state),'blocker':clean(blocker) or None,
            'updatedAt':r.get('updated_utc'),'active':active,'counts':r.get('counts',{}),'catalog':catalog,
            'maxWorkers':r.get('max_workers'),'threadsPerSolver':r.get('cpus_per_solver'),
            'totalTimeLimit':r.get('total_time_limit'),'totalIterationLimit':r.get('total_iteration_limit'),
            'resources':{k:r.get('resources',{}).get(k) for k in ('available_ram_gb','free_disk_gb','admit')},
            'definitionBlockers':[clean(x) for x in r.get('definition_blockers',[])]}

def records(folder, requirement_version):
    path=Path(folder)/'fleet.sqlite3'
    if not path.exists():return []
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=5)) as db:
        db.row_factory=sqlite3.Row
        entries=db.execute("SELECT * FROM jobs WHERE record_path IS NOT NULL ORDER BY rowid").fetchall()
    result=[]
    for e in entries:
        p=(Path(folder)/e['record_path']).resolve()
        if not p.is_relative_to(Path(folder).resolve()):raise ValueError('Fleet record outside run')
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=e['record_sha256']:raise ValueError('Fleet committed record checksum changed')
        r=json.loads(raw)
        if r.get('candidate_sha256')!=e['candidate_sha256'] or r.get('job_id')!=e['job_id']:
            raise ValueError('Fleet candidate identity changed')
        # Fresh positive claims require the coordinator's full current evidence
        # recheck. Missing adapters cannot become positive from a stored boolean.
        verdict={};current=r.get('requirement_version')==requirement_version
        if current and (r.get('benchmark_reached') or r.get('verified_feasible')):
            try:
                script=Path(folder).parent.parent/'fleet.py'
                spec=importlib.util.spec_from_file_location('pristine_fleet_feed_recheck',script)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                verdict=module.revalidate_benchmark_record(Path(folder),dict(e))
            except (OSError,ValueError,KeyError,AttributeError,ImportError,TypeError):verdict={}
        comp=verdict.get('competitive_comparison',{})
        result.append({'id':clean(r['job_id']),'evaluationId':r['candidate_sha256'],'family':clean(r['family']),
                       'study':Path(folder).name+' round '+str(r.get('round')),'fidelity':r.get('fidelity','native'),
                       'fuelKg':finite(r.get('burned_block_fuel_kg')),'verified':current and verdict.get('feasible') is True,
                       'requirementVersion':r.get('requirement_version'),'fuelUpperKg':comp.get('candidate_upper_bound_kg'),
                       'competitiveComparisonVerified':comp.get('required') is True and comp.get('passed') is True,
                       'benchmarkMet':current and verdict.get('benchmark_reached') is True,
                       'reason':clean('; '.join(r.get('blockers',[])) or r.get('status')),
                       'nativeCalls':r.get('native_calls',0),'runtimeS':r.get('runtime_s'),'completedAt':r.get('completed_utc')})
    return result
