"""Publish an allowlisted results summary to the Mk II lab. No solver work is launched."""
import argparse,contextlib,csv,datetime,hashlib,io,json,math,os,re,sqlite3,subprocess,sys,time,urllib.request,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/'.local/lab-publisher'
NAMES=['Conventional swept wing','Strut-braced wing','Box wing','Joined wing','Blended wing body','Annular wing']
CAMPAIGN=ROOT.parent/'Pristine_Skies_Optimization/continuous_runs/continuous_v4'
MAX_SNAPSHOT_BYTES=1536*1024
MAX_REQUEST_BYTES=2*1024*1024
MAX_VISIBLE_RECORDS=5000

def json_text(value):
    return json.dumps(value,separators=(',',':'),ensure_ascii=False,allow_nan=False)

def snapshot_wire_bytes(data):
    # dataJson is a JSON string inside the request. Count its second escaping
    # layer as well as multibyte UTF-8; raw data JSON length can undercount both.
    return len(json_text({'dataJson':json_text(data)}).encode('utf-8'))

def bound_snapshot(data,max_bytes=MAX_SNAPSHOT_BYTES,max_rows=MAX_VISIBLE_RECORDS):
    """Keep the newest row prefix while preserving all aggregate/catalog data."""
    rows=data['candidates'];notes=list(data.get('notes',[]));total=data['summary']['records']
    def with_rows(count):
        return {**data,'candidates':rows[:count],
                'notes':notes+[f'Showing {count} of {total} records. Newest records are retained within the dashboard byte and row limits; summary counts include every saved evaluation.']}
    empty=with_rows(0);metadata_bytes=snapshot_wire_bytes(empty)
    if metadata_bytes>max_bytes:
        raise ValueError(f'Snapshot metadata alone requires {metadata_bytes} UTF-8 wire bytes, exceeding the {max_bytes}-byte limit; summaries and catalog were not truncated.')
    low,high=0,min(len(rows),max_rows)
    while low<high:
        middle=(low+high+1)//2
        if snapshot_wire_bytes(with_rows(middle))<=max_bytes:low=middle
        else:high=middle-1
    return with_rows(low)

def active_campaign():
    config=read(LOCAL/'config.json') if (LOCAL/'config.json').exists() else {}
    name=config.get('activeCampaign','continuous_v4')
    if not re.fullmatch('[A-Za-z0-9_-]+',name):raise ValueError('Invalid active campaign')
    return CAMPAIGN.parent/name
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def worker_alive(pid):
    if not isinstance(pid,int) or pid<=0:return False
    if os.name!='nt':
        try:os.kill(pid,0);return True
        except ProcessLookupError:return False
        except PermissionError:return None
    command=f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; [bool]($p -and ($p.CommandLine -like '*runner.py*continuous*' -or $p.CommandLine -like '*fleet.py*run*'))"
    try:
        result=subprocess.run(['powershell.exe','-NoProfile','-Command',command],capture_output=True,text=True,timeout=10)
        value=result.stdout.strip().lower()
        return value=='true' if result.returncode==0 and value in ('true','false') else None
    except (OSError,subprocess.TimeoutExpired):return None
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');os.replace(tmp,path)
def clean(value):
    text=str(value or '')
    if re.search(r'[A-Za-z]:[\\/]|/Users/|/home/|Traceback',text):return 'Evaluation failed; detailed local log retained'
    return text[:400]
def datasets(root=ROOT):
    rows={}
    # Derived corrected rows replace their original evaluation identity.
    files=sorted((root/'data').glob('*.json'),key=lambda p:('_corrected' in p.stem or '_audited' in p.stem,p.name))
    for path in files:
        data=read(path)
        if not isinstance(data,list):continue
        for row in data:
            if not isinstance(row,dict) or not row.get('evaluation_id') or not row.get('family','').startswith('PS-RL-B'):continue
            rows[row['evaluation_id']]=row
    return list(rows.values())
def benchmark_metadata(root=ROOT):
    package=root.parent/'Pristine_Skies_Optimization'
    registry=read(package/'requirements.v3.json')
    requirements={r['id']:r for r in registry['requirements']}
    target=requirements['block_fuel_target']['criterion']
    rule=requirements.get('competitive_mission_comparison',{}).get('criterion',{})
    path=package/'benchmarks/competitive.v1.json'
    comparison=read(path) if path.exists() else {}
    source=comparison.get('reference_source',{})
    url=source.get('url','')
    # The live page allows this primary source only; local paths are never sent.
    if not url.startswith('https://icec.icao.int/'):url=None
    references=[{'id':clean(r['id']),'name':clean(r.get('name',r['id'])),'fuelKg':r['fuel_kg']}
                for r in comparison.get('reference_fuel_kg',[])]
    return {'requirementVersion':registry['version'],'targetKg':target['maximum_kg'],
            'provisional':target.get('provisional',False),'improvementFraction':rule.get('improvement_fraction'),
            'matchedComparisonStatus':'Unverified','referenceSource':{'title':clean(source.get('title')),'url':url},
            'references':references,'comparisonNote':clean(comparison.get('comparison_note'))+
            (' Existing-design review is mandatory; applicable aircraft extend the matched comparator set. Prototype and component evidence requires a separate method-validation review.' if rule.get('existing_design_review',{}).get('required') else '')}

def current_benchmark_met(row,benchmark):
    fuel=row.get('fuelKg');upper=row.get('fuelUpperKg');target=benchmark['targetKg']
    valid=lambda n:isinstance(n,(float,int)) and not isinstance(n,bool) and math.isfinite(n) and n>0
    return bool(row.get('requirementVersion')==benchmark['requirementVersion']
                and row.get('benchmarkMet') is True and row.get('verified') is True
                and row.get('competitiveComparisonVerified') is True
                and valid(fuel) and valid(upper) and fuel<=upper<=target)

def recheck_published_benchmark(folder,entry):
    """Only positive archived claims incur full current evidence revalidation."""
    registry=read(folder.parent.parent/'requirements.v3.json')
    plan=read(folder/'plan.json')
    if registry!=plan['registry']:
        raise ValueError('Archived benchmark used different requirements')
    # Use the same evidence gate as the worker. No solver work is launched.
    module_path=str(ROOT.parent/'Pristine_Skies_Optimization')
    original_path=list(sys.path)
    try:
        sys.path.insert(0,module_path)
        from continuous import revalidate_saved_benchmark
        return revalidate_saved_benchmark(folder,entry,plan['inputs'],registry)
    finally:
        sys.path[:]=original_path

def continuous_records(folder=CAMPAIGN,current_requirement_version=None):
    dbfile=folder/'campaign.sqlite3'
    if not dbfile.exists():return []
    db=sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro',uri=True,timeout=5)
    db.row_factory=sqlite3.Row
    try:records=db.execute("SELECT * FROM candidates WHERE status='completed' ORDER BY slot").fetchall()
    finally:db.close()
    results=[]
    for entry in records:
        path=(folder/entry['record_path']).resolve()
        if not path.is_relative_to(folder.resolve()):raise ValueError('Continuous record outside campaign')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=entry['record_sha256']:raise ValueError('Continuous record checksum changed')
        r=json.loads(raw);p=r['candidate'];v=r.get('verdict',{})
        if p['candidate_sha256']!=entry['candidate_sha256']:raise ValueError('Continuous candidate identity mismatch')
        version=v.get('requirement_version')
        current=current_requirement_version is None or version==current_requirement_version
        recheck_reason=None
        if current and (v.get('benchmark_reached') is True or v.get('feasible') is True):
            try:
                v=recheck_published_benchmark(folder,entry)
                if v.get('feasible') is not True:
                    recheck_reason='Archived acceptance failed current evidence revalidation'
            except Exception:
                # An inaccessible archive or reviewed source never stays a win.
                v={'feasible':False,'benchmark_reached':False}
                recheck_reason='Archived benchmark evidence is unavailable or has changed'
        competitive=v.get('competitive_comparison',{})
        results.append({'id':p['tag'],'evaluationId':p['candidate_sha256'],'family':'MK-II-'+p['design'],
                        'study':folder.name+' round '+str(p['round']),'fidelity':'full',
                        'fuelKg':r.get('conditional_burned_block_fuel_kg'),'verified':v.get('feasible') is True and current,
                        'requirementVersion':version,'fuelUpperKg':competitive.get('candidate_upper_bound_kg'),
                        'competitiveComparisonVerified':competitive.get('required') is True and competitive.get('passed') is True and current,
                        'benchmarkMet':v.get('benchmark_reached') is True and v.get('feasible') is True and current,
                        'reason':clean('; '.join(filter(None,[recheck_reason,p.get('repair_action'),
                            ('Fuel capacity shortfall '+str(round(r['fuel_loading']['shortfall_kg']))+' kg') if r.get('fuel_loading',{}).get('shortfall_kg',0)>0 else ('Estimated fuel capacity screen passed' if r.get('fuel_loading',{}).get('capacity_screen_pass') else None),
                            r.get('study_error') or r.get('refinement_blocker'),r.get('mission_blocker')])) or 'Mandatory verification requirements remain unresolved'),
                        'nativeCalls':r.get('coarse_native_calls',0),'runtimeS':None,'completedAt':r.get('completed_utc')})
    return results
def campaign_progress(folder=None):
    if folder is None:
        import fleet_feed
        config=read(LOCAL/'config.json') if (LOCAL/'config.json').exists() else {}
        fleet=fleet_feed.folder_for(ROOT,config)
        if fleet is not None:return fleet_feed.progress(fleet,worker_alive)
    folder=Path(folder) if folder is not None else active_campaign()
    path=folder/'status.json'
    r=None;attempt=None;dbpath=folder/'campaign.sqlite3'
    if dbpath.exists():
        with contextlib.closing(sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True,timeout=5)) as db:
            row=db.execute("SELECT value FROM meta WHERE name='live_status'").fetchone()
            if row:r=json.loads(row[0])
            if r and r.get('active_candidate'):
                row=db.execute("SELECT attempt FROM candidates WHERE tag=? AND status='pending'",(r['active_candidate'],)).fetchone()
                if row:attempt=row[0]
    if r is None:
        if not path.exists():return None
        r=read(path)
    if r.get('status') in ('running','waiting_for_disk'):
        alive=worker_alive(r.get('pid'))
        if alive is not True:
            r['status']='blocked'
            r['blocker']=('Worker process is no longer running; last saved progress retained. Check the local worker error log.' if alive is False else 'Worker process could not be checked; activity is unconfirmed.')
    interim=None
    if attempt:
        candidate_folder=(folder/attempt).resolve()
        if not candidate_folder.is_relative_to((folder/'attempts').resolve()):raise ValueError('Interim result outside campaign attempts')
        for name in ('refined_coupled.json','coupled.json'):
            path=candidate_folder/'verification'/name
            if path.exists():
                value=read(path);mission=value.get('mission') or {};loading=value.get('loading') or {}
                interim={'candidate':clean(r.get('active_candidate')),'verified':False,'complete':False,
                         'fuelKg':mission.get('burned_block_fuel_kg'),'capacityKg':loading.get('capacity_kg'),
                         'requiredKg':loading.get('required_kg'),'capacityScreenPass':loading.get('capacity_screen_pass') is True,
                         'basis':'Finer-grid conditional estimate' if name.startswith('refined') else 'Coarse-grid conditional estimate'}
                break
    return {'name':folder.name,'state':clean(r.get('status')),'activeCandidate':clean(r.get('active_candidate')) or None,
            'stage':clean(r.get('stage')),'round':r.get('round'),'configuration':r.get('configuration_in_round'),
            'nativeCall':r.get('native_call'),'completed':r.get('new_completed_by_design',{}),
            'totalTimeLimit':r.get('total_time_limit'),'totalIterationLimit':r.get('total_iteration_limit'),
            'updatedAt':r.get('updated_utc'),'blocker':clean(r.get('blocker')) or None,
            'repairAction':clean(r.get('repair_action')),'parentCandidate':clean(r.get('parent_candidate')),
            'interim':interim,
            'definitionBlockers':[clean(x) for x in r.get('mandatory_definition_blockers',[])]}
def build(root=ROOT):
    benchmark=benchmark_metadata(root)
    rows=datasets(root)
    candidates=[]
    for r in rows:
        reason=r.get('rejection_reason') or r.get('status')
        if r.get('span_screen_pass') is False:reason='Native physical span exceeds the 42 m limit'
        # These historical research datasets have no full-aircraft evidence
        # revalidation adapter. Cached eligibility flags cannot prove acceptance.
        verified=False
        candidates.append({'id':clean(r['design_id']),'evaluationId':r['evaluation_id'],'family':r['family'],
                           'study':clean(r.get('experiment')),'fidelity':r.get('fidelity','unknown'),
                           'fuelKg':r.get('burned_block_kg_est'),'verified':verified,'reason':clean(reason),
                           'nativeCalls':r.get('solver_calls',0),'runtimeS':r.get('runtime_s')})
    campaign_root=root.parent/'Pristine_Skies_Optimization/continuous_runs'
    continuous=[];seen=set()
    for folder in sorted(campaign_root.glob('continuous_v*'),key=lambda p:int(p.name[12:]) if p.name[12:].isdigit() else -1):
        if not re.fullmatch(r'continuous_v\d+',folder.name):continue
        for row in continuous_records(folder,benchmark['requirementVersion']):
            # A resumed or copied campaign must not multiply a candidate identity.
            if row['evaluationId'] in seen:continue
            seen.add(row['evaluationId']);continuous.append(row)
    candidates.sort(key=lambda r:(r['family'],r['study'],r['evaluationId']))
    candidates=list(reversed(continuous))+candidates
    import fleet_feed
    local_config=read(root/'.local/lab-publisher/config.json') if (root/'.local/lab-publisher/config.json').exists() else {}
    fleet_folder=fleet_feed.folder_for(root,local_config)
    fleet_rows=fleet_feed.records(fleet_folder,benchmark['requirementVersion']) if fleet_folder is not None else []
    for historical in local_config.get('historicalFleets',[]):
        if historical!=local_config.get('activeFleet'):
            previous=fleet_feed.folder_for(root,{'activeFleet':historical})
            fleet_rows=fleet_feed.records(previous,benchmark['requirementVersion'])+fleet_rows
    candidates=list(reversed(fleet_rows))+candidates
    fleet_catalog=[]
    if fleet_folder is not None:
        fleet_catalog=fleet_feed.progress(fleet_folder,worker_alive).get('catalog',[])
    families=[]
    for i,name in enumerate(NAMES):
        f=f'PS-RL-B{i:02d}';subset=[r for r in candidates if r['family']==f]
        baseline=next((r for r in subset if r['study']=='baseline'),None)
        families.append({'id':f,'name':name,'records':len(subset),'nativeCalls':sum(r['nativeCalls'] for r in subset),
                         'outcome':baseline['reason'] if baseline else 'No baseline outcome recorded'})
    for design,name in [('A','Mk II A · conventional'),('B','Mk II B · strut-braced'),('C','Mk II C · canard')]:
        f='MK-II-'+design;subset=[r for r in candidates if r['family']==f]
        families.insert(ord(design)-ord('A'),{'id':f,'name':name,'records':len(subset),
                        'nativeCalls':sum(r['nativeCalls'] for r in subset),
                        'outcome':subset[0]['reason'] if subset else 'Continuous search awaiting first result'})
    by_family={f['id']:f for f in families}
    for item in fleet_catalog:
        if not item['enabled']:continue
        family=item['id'];subset=[r for r in candidates if r['family']==family]
        value={'id':family,'name':item['name'],'records':len(subset),
               'nativeCalls':sum(r['nativeCalls'] for r in subset),
               'outcome':subset[0]['reason'] if subset else 'Queued for concurrent native evaluation'}
        if family in by_family:by_family[family].update(value)
        else:families.append(value);by_family[family]=value
    ref=None
    if (root/'data/reference.json').exists():
        r=read(root/'data/reference.json');m=r.get('mission') or {}
        # Read only the referenced result within this research workspace.
        p=Path(r['result_path']).resolve()
        if not p.is_relative_to(root.resolve()):raise ValueError('Reference result outside workspace')
        loading=read(p)['sections'].get('coupled',{}).get('loading',{})
        ref={'fuelKg':m.get('burned_block_fuel_kg'),'takeoffKg':m.get('takeoff_mass_kg'),
             'reserveKg':m.get('carried_reserve_fuel_kg'),'capacityShortfallKg':loading.get('shortfall_kg')}
    mesh=None
    if (root/'data/mesh_check.json').exists():
        m=read(root/'data/mesh_check.json');points=m.get('points',[])
        if len(points)>1 and points[-1].get('cdiw'):
            mesh={'relativeChange':abs(points[-1]['cdiw']-points[-2]['cdiw'])/abs(points[-1]['cdiw']),'limit':.01}
    return bound_snapshot({'summary':{'records':len(candidates),'nativeCalls':sum(r['nativeCalls'] for r in candidates),
                       'verified':sum(r['verified'] for r in candidates),
                       'benchmarkMet':any(current_benchmark_met(r,benchmark) for r in candidates),
                       'continuousRecords':len(continuous),'fleetRecords':len(fleet_rows)},
            'families':families,'candidates':candidates,'reference':ref,'mesh':mesh,'benchmark':benchmark,'fleetCatalog':fleet_catalog,
            'blockers':['Candidate-bound search and reviewed applicability of existing designs/models; additional matched comparisons and method validation where relevant',
                        'Matched 180-passenger mission calculations and uncertainty bounds for A320neo, 737 MAX 8 and A321neo',
                        'Converged complete-aircraft trimmed polars and independent numerical/physical validation',
                        'Complete structures, joints, fuel packaging and loading/CG evidence',
                        'Validated installed propulsion, high-lift and field-performance data; declared maximum landing mass',
                        'Configuration-specific control, stability, flutter, fatigue and damage-tolerance evidence'],
            'notes':['Research datasets are deduplicated by evaluation ID. Continuous Mk II A/B/C results are read from checksum-verified committed records and shown newest first. Geometry screens are not aerodynamic solves.',
                     'Concurrent fleet records retain separate model identities and explicit method limitations. Active workers and the complete catalog are shown separately; blocked references are not counted as completed solves.',
                     'Synthetic RL fixtures are excluded. Reference replay and mesh diagnostics are shown separately.',
                     'Verified counts and benchmark acceptance require the current requirements version. Archived verdicts cannot satisfy a newer benchmark.',
                     'Fleet native-call counts include refinement and method challenges. Earlier continuous records count coarse calls and research records count pilot calls; separate standalone diagnostics are excluded.']})
def state():
    try:
        proc=subprocess.run(['tasklist','/FO','CSV','/NH'],capture_output=True,text=True,timeout=15)
        if proc.returncode:return 'unknown'
        names={r[0].lower() for r in csv.reader(io.StringIO(proc.stdout)) if r}
        return 'solver-active' if names & {'vspaero.exe','vspscript.exe'} else 'idle'
    except (OSError,subprocess.TimeoutExpired):return 'unknown'
def post(url,key,body):
    payload=json_text(body).encode('utf-8')
    if len(payload)>MAX_REQUEST_BYTES:
        raise ValueError(f'Publisher request requires {len(payload)} UTF-8 bytes, exceeding the {MAX_REQUEST_BYTES}-byte API limit; progress metadata or the request envelope must be reduced explicitly.')
    req=urllib.request.Request(url,data=payload,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=30) as response:
        data=json.load(response)
        if not data.get('ok'):raise ValueError('Publisher acknowledgement missing')
        return data
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once',action='store_true');parser.add_argument('--export',type=Path)
    args=parser.parse_args()
    if args.export:save(args.export,build());return
    config=read(LOCAL/'config.json');key=(LOCAL/'publish.key').read_text().strip()
    if not config['url'].startswith('https://pristine-skies-mk-ii-lab.vercel.app/'):raise ValueError('Unexpected publisher destination')
    LOCAL.mkdir(parents=True,exist_ok=True)
    lock=(LOCAL/'worker.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
    import msvcrt
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise SystemExit('Publisher already running')
    previous=None;previous_progress=None;last_contact=0.;backoff=15
    try:
        while not (LOCAL/'STOP').exists():
            try:
                data=build();serialized=json_text(data)
                revision=hashlib.sha256(serialized.encode('utf-8')).hexdigest()
                progress=campaign_progress();progress_identity=json.dumps(progress,sort_keys=True)
                if revision!=previous or progress_identity!=previous_progress or time.monotonic()-last_contact>=60:
                    body={'schema':1,'kind':'snapshot' if revision!=previous else 'heartbeat','revision':revision,'observedAt':now(),'runState':state(),'progress':progress}
                    if body['kind']=='snapshot':body['dataJson']=serialized
                    result=post(config['url'],key,body)
                    previous=revision;previous_progress=progress_identity;last_contact=time.monotonic();backoff=15
                    save(LOCAL/'status.json',{'state':'connected','pid':os.getpid(),'lastSuccessAt':now(),'revision':revision,'kind':body['kind'],'records':data['summary']['records']})
                    print(now(),body['kind'],'published',data['summary']['records'],'records',flush=True)
                if args.once:break
                time.sleep(15)
            except Exception as exc:
                if isinstance(exc,urllib.error.HTTPError) and exc.code==409:previous=None
                save(LOCAL/'status.json',{'state':'retrying','pid':os.getpid(),'errorType':type(exc).__name__,'error':clean(str(exc)),'httpStatus':getattr(exc,'code',None),'at':now()})
                print(now(),'publisher retry',type(exc).__name__,getattr(exc,'code',''),clean(str(exc)),flush=True)
                if args.once:raise SystemExit(1)
                time.sleep(backoff);backoff=min(120,backoff*2)
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
if __name__=='__main__':main()
