"""Policy-gradient smoke tests and matched-budget direct comparators."""
import math
import time
import numpy as np
from .core import ROOT,identity,save,read,code_hash
from .environments import DesignEnv,SchedulingEnv,TrainingBlocked

def rollout(env,policy,seed):
    observation,_=env.reset(seed=seed)
    trace=[]
    while True:
        action=policy(observation)
        observation,reward,done,truncated,info=env.step(action)
        trace.append(dict(info,reward=reward))
        if done or truncated:
            return reward,trace

def train_policy(env,episodes,seed):
    rng=np.random.default_rng(seed)
    observation,_=env.reset(seed=seed)
    weights=np.zeros((env.action_size,len(observation)))
    sigma=.30
    baseline=0.
    history=[]
    for episode in range(episodes):
        scores=[]
        def policy(state):
            noise=rng.normal(size=env.action_size)
            scores.append(np.outer(noise/sigma,state))
            return np.tanh(weights@state+sigma*noise)
        reward,trace=rollout(env,policy,seed+episode)
        gradient=(reward-baseline)*sum(scores)/len(scores)
        weights+=.035*gradient/max(1.,float(np.linalg.norm(gradient)))
        baseline=.9*baseline+.1*reward
        history.append({"episode":episode,"reward":reward,"evaluations":len(trace)})
    return weights,history

def design_fixture(heldout=False):
    mission={"version":"SOFTWARE-FIXTURE","payload_kg":18000,"range_m":5556000}
    family="SOFTWARE-DESIGN-FIXTURE"
    optimum=(.47,-.33) if heldout else (.60,-.40)
    def evaluate(f,p,m):
        return {"fixture":True,"training_eligible":True,"verified_feasible":True,"family":f,
                "parameters":p,"mission_sha256":identity(m),
                "burned_block_kg":16000+2200*(p["a"]-optimum[0])**2+1900*(p["b"]-optimum[1])**2}
    base=evaluate(family,{"a":0.,"b":0.},mission)
    return DesignEnv(family,{"a":(-1.,1.),"b":(-1.,1.)},base,mission,evaluate,steps=5,fixture=True)

def scheduling_fixture(heldout=False,reference=1.):
    phase={"phase":"cruise","altitude_m":10668,"speed_m_s":231.3,"pump_available":True}
    phases=[dict(phase,pump_available=i!=4) for i in range(8)]
    cfg={"fixture":True,"validated":True,"capacity_kg":[6500.,6200.],"unusable_kg":[100.,100.],
         "initial_kg":[5500.,4200.] if heldout else [5600.,4000.],"tank_x_m":[15.,26.],
         "empty_and_payload_kg":64000.,"dry_cg_x_m":19.5,"pump_mass_kg":85.,"pump_rate_kg_s":.45,
         "pump_energy_J_kg":1800.,"fuel_energy_J_kg":14e6,"dt_s":480.,"delay_steps":1,"phases":phases,
         "feed_order":[0,1],"reserve_kg":2200.}
    def physics(state):
        cg=state["cg_x_m"]
        return {"valid":18.8<=cg<=20.5,"fuel_kg_s":.95+.22*(cg-19.95)**2,"trim_deg":3*(19.95-cg),
                "static_margin":(20.8-cg)/5,"loads":None,"margins":{"cg_m":min(cg-18.8,20.5-cg)}}
    return SchedulingEnv(cfg,physics,reference,fixture=True)

def schedule_reference(heldout):
    _,trace=rollout(scheduling_fixture(heldout),lambda state:[0.],0)
    return trace[-1]["burned_kg"]

def direct_fixture(env,method,seed,calls):
    rng=np.random.default_rng(seed)
    p=env.baseline["parameters"]
    names=list(p)
    if method=="CMA-ES":
        import cma
        strategy=cma.CMAEvolutionStrategy([0.,0.],.45,{"seed":seed+1,"bounds":[-1,1],"popsize":6,"verbose":-9})
    scores=[]
    best=None
    for offset in range(0,calls,6):
        n=min(6,calls-offset)
        choices=strategy.ask(number=n) if method=="CMA-ES" else rng.uniform(-1,1,(n,2))
        batch=[]
        for x in choices:
            trial=dict(zip(names,map(float,x)))
            result=env.evaluate(env.family,trial,env.mission)
            score=result["burned_block_kg"]/env.baseline["burned_block_kg"]
            batch.append(score)
            if best is None or score<best[0]:
                best=(score,trial)
            scores.append({"evaluations":len(scores)+1,"best_ratio":best[0]})
        if method=="CMA-ES" and n==6:
            strategy.tell(choices,batch)
    return scores,best[1]

def smoke(kind,episodes=24,seeds=(11,23,37)):
    if episodes<1:
        raise ValueError("Positive smoke episode count required")
    records=[]
    for seed in seeds:
        start=time.monotonic()
        if kind=="design":
            env=design_fixture()
            test=design_fixture(True)
        else:
            env=scheduling_fixture(reference=schedule_reference(False))
            test=scheduling_fixture(True,reference=schedule_reference(True))
        weights,history=train_policy(env,episodes,seed)
        reward,trace=rollout(test,lambda state:np.tanh(weights@state),seed)
        record={"seed":seed,"weights":weights.tolist(),"training":history,"heldout_reward":reward,
                "heldout_trace":trace,"training_calls":sum(r["evaluations"] for r in history)}
        if kind=="design":
            record["direct"]={}
            record["unmodified_heldout_ratio"]=1.
            for method in ("random","CMA-ES"):
                scores,params=direct_fixture(env,method,seed,record["training_calls"])
                heldout=test.evaluate(test.family,params,test.mission)["burned_block_kg"]/test.baseline["burned_block_kg"]
                record["direct"][method]={"history":scores,"heldout_ratio":heldout,"parameters":params}
        else:
            record["policies"]={}
            for name,policy in [("no transfer",lambda state:[0.]),("deterministic",lambda state:[float(np.clip(.65-state[3]*5,-1,1))])]:
                score,track=rollout(test,policy,seed)
                record["policies"][name]={"reward":score,"trace":track}
        record["runtime_s"]=time.monotonic()-start
        records.append(record)
    out={"classification":"SOFTWARE FIXTURE ONLY","kind":kind,"records":records,
         "code_revision":code_hash(),"episodes":episodes,
         "training": "Linear tanh Gaussian REINFORCE policy, fixed exploration and running baseline",
         "aircraft_training_eligible":False}
    save(ROOT/"artifacts/software_smoke"/(kind+".json"),out)
    return out

def held_out(kind):
    source=ROOT/'artifacts/software_smoke'/(kind+'.json')
    trained=read(source)
    records=[]
    for row in trained['records']:
        env=design_fixture(True) if kind=='design' else scheduling_fixture(True,schedule_reference(True))
        weights=np.asarray(row['weights'])
        reward,trace=rollout(env,lambda state:np.tanh(weights@state),row['seed'])
        records.append({'seed':row['seed'],'reward':reward,'trace':trace})
    out={'classification':'SOFTWARE FIXTURE ONLY','kind':kind,'source':str(source),
         'source_identity':identity(trained),'code_revision':code_hash(),'records':records,'training_calls':0}
    save(ROOT/'artifacts/software_smoke'/(kind+'_heldout.json'),out)
    return out

def require_aircraft_training(kind):
    if kind=="design":
        raise TrainingBlocked("No candidate has candidate-bound evidence for all mandatory requirements and a verified matched-mission fuel reference.")
    raise TrainingBlocked("No verified fixed aircraft tank graph, pump data, fuel/CG/trim envelope, and matched reference schedule.")
