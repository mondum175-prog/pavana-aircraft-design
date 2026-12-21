import datetime,hashlib,json,math,os,subprocess,time,uuid
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LEGACY=ROOT.parent/'Pristine_Skies_Optimization'
PROJECT=Path('C:/Users/Monish/Documents/Codex/2026-10-22/files-pasted-by-the-user-you/outputs/Pristine_Skies_MkII_Development_2026-10-22')
VSP=Path('C:/Users/Monish/Downloads/OpenVSP-3.51.1-win64-Python3.13/OpenVSP-3.51.1-win64')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def identity(value):return hashlib.sha256(canonical(value).encode()).hexdigest()
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(temp,path)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def finite(value,name,positive=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError(name+' must be finite numeric')
    if positive and value<=0:raise ValueError(name+' must be positive')
    return float(value)

@lru_cache(maxsize=1)
def code_hash():
    return identity({p.relative_to(ROOT).as_posix():digest(p) for p in sorted((ROOT/'ps').rglob('*.py'))})

def legacy():
    import sys
    if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))

def execute_script(code,folder,timeout_s=180):
    folder=Path(folder).resolve()
    if not folder.is_relative_to(ROOT) or 'sources' in folder.relative_to(ROOT).parts:raise ValueError('Native output must stay in generated project directories')
    folder.mkdir(parents=True,exist_ok=True)
    script=folder/'reproduce.vspscript'
    if script.exists():raise ValueError('Native attempt already exists; use a new job folder')
    script.write_text(code,encoding='utf-8');t=time.monotonic()
    with (folder/'console.log').open('w') as log:
        p=subprocess.Popen([str(VSP/'vspscript.exe'),'-script',str(script)],cwd=folder,stdout=log,stderr=subprocess.STDOUT,
                           env={**os.environ,'OMP_NUM_THREADS':'2'})
        try:p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True);p.wait(timeout=15)
        except KeyboardInterrupt:
            subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True);p.wait(timeout=15)
            raise
    text=(folder/'console.log').read_text(errors='replace')
    out={'exit_code':p.returncode,'runtime_s':time.monotonic()-t,'status':'completed' if p.returncode==0 and 'API_ERROR:' not in text and 'ERR:' not in text else 'native_failure',
         'script_sha256':digest(script),'vspscript_sha256':digest(VSP/'vspscript.exe'),'log_path':str(folder/'console.log')}
    save(folder/'execution.json',out);return out,text

FOOTER='while(GetNumTotalErrors()>0){ErrorObj e=PopLastError();Print("API_ERROR: "+e.GetErrorString());}}'
