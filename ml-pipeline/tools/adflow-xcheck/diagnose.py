"""KKT diagnosis of an opt_airfoil.py run from its pyOptSparse history (read only): python diagnose.py <case> [move limit] [te min]"""
import sys,json,shutil,numpy as np
from scipy.optimize import nnls
from sqlitedict import SqliteDict
B=sys.argv[1]; ML=float(sys.argv[2]); TM=float(sys.argv[3])
shutil.copy(B+'/opt_hist_r001.hst','/tmp/diag.hst')
db=SqliteDict('/tmp/diag.hst'); n=int(db['last']); recs=[db[str(i)] for i in range(n+1) if str(i) in db]
labels=json.load(open(B+'/design_variables_latest.json'))['shape_labels']
g=[r for r in recs if 'funcsSens' in r]; f=[r for r in recs if 'funcs' in r]
print('evaluations',len(f),'gradients',len(g),'failed',sum(bool(r.get('fail')) for r in recs)); print('keys',list(g[-1]['funcsSens'].keys()),list(g[-1]['xuser'].keys()))
def grab(r):
    s=r['funcsSens']; k0=[k for k in r['xuser'] if 'alpha' in k][0]
    def v(c): return np.concatenate([np.atleast_1d(np.squeeze(np.asarray(s[c][k],float))) if k in s[c] else np.zeros(np.size(r['xuser'][k])) for k in (k0,'shape')])
    return np.concatenate([np.atleast_1d(r['xuser'][k0]),np.atleast_1d(r['xuser']['shape'])]),v
for r in (g[len(g)//3],g[2*len(g)//3],g[-1]):
    x,v=grab(r); sc=1e4/100.0  # objective = 100*cd, so counts = obj*100
    names=['alpha']+labels; s=r['funcsSens']; obj=[k for k in s if 'obj' in k][0]; cs=[k for k in s if k in('cl_con','cm_con','area')]
    go=v(obj)*sc; 
    if np.linalg.norm(go)==0: continue
    up=[i for i in range(1,len(x)) if x[i]>=ML-1e-7]; lo=[i for i in range(1,len(x)) if x[i]<=(-ML if i<len(x)-1 else TM)+1e-7]
    # minimise |go - lam_cl*dcl - lam_cm*dcm(>=0) - lam_area*dA(>=0) + mu_up - mu_lo|, scaled per 0.001 chord and 0.01 deg
    W=np.r_[0.01,np.full(len(x)-1,1e-3)]; A=[]; nm=[]
    for c in cs:
        A.append(v(c)*W); nm.append(c)
        if c=='cl_con': A.append(-v(c)*W); nm.append('-cl_con')
    for i in up: e=np.zeros(len(x)); e[i]=-1; A.append(e); nm.append('upper bound '+names[i])
    for i in lo: e=np.zeros(len(x)); e[i]=1; A.append(e); nm.append('lower bound '+names[i])
    A=np.array(A).T; lam,res=nnls(A,go*W); q=go*W-A@lam
    print('gradient %d: |g| %.3f, unexplained %.4f (%.1f%%), at bounds: %s'%(r['iter'] if 'iter' in r else -1,np.linalg.norm(go*W),np.linalg.norm(q),100*np.linalg.norm(q)/np.linalg.norm(go*W),[names[i] for i in up+lo]))
    print('  multipliers',{a:round(float(b),4) for a,b in zip(nm,lam)})
    j=np.argsort(-abs(q))[:6]; print('  largest leftover (counts per 0.001c, or 0.01 deg)',[(names[i],round(float(q[i]),4)) for i in j])
