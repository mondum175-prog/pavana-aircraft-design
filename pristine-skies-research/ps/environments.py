"""Sequential design and fixed-airframe fuel scheduling environments."""
import math
import copy
import numpy as np
from .core import identity,finite

class TrainingBlocked(ValueError):
    pass

def eligible(result,mission,fixture=False):
    # No physical evidence adapter is approved yet. Boolean labels alone must
    # never authorize aircraft training through the public environment API.
    return (fixture is True and result.get("mission_sha256")==identity(mission)
            and result.get("verified_feasible") is True
            and result.get("training_eligible") is True
            and bool(result.get("fixture"))==fixture
            and isinstance(result.get("burned_block_kg"),(float,int))
            and math.isfinite(result["burned_block_kg"])
            and result["burned_block_kg"]>0)

class DesignEnv:
    def __init__(self, family, bounds, baseline, mission, evaluator, steps=5, fixture=False):
        if steps<1 or not eligible(baseline,mission,fixture):
            raise TrainingBlocked("A versioned, feasible, matched-mission reference is required")
        if baseline["family"]!=family:
            raise ValueError("Reference family mismatch")
        self.family=family
        self.bounds=copy.deepcopy(bounds)
        self.baseline=copy.deepcopy(baseline)
        self.mission=copy.deepcopy(mission)
        self.mission_hash=identity(self.mission)
        if any(not math.isfinite(lo) or not math.isfinite(hi) or lo>=hi for lo,hi in bounds.values()):
            raise ValueError("Finite ordered parameter bounds required")
        self.evaluate=evaluator
        self.steps=steps
        self.fixture=fixture
        self.names=list(bounds)
        self.action_size=len(bounds)

    def observation(self):
        design=[2*(self.parameters[n]-lo)/(hi-lo)-1 for n,(lo,hi) in self.bounds.items()]
        feasible=float(eligible(self.current,self.mission,self.fixture))
        ratio=self.current["burned_block_kg"]/self.baseline["burned_block_kg"] if feasible else 0.
        return np.array([*design,self.remaining/self.steps,ratio,feasible,1.],dtype=float)

    def reset(self,seed=None):
        self.parameters=dict(self.baseline["parameters"])
        self.current=self.baseline
        self.remaining=self.steps
        return self.observation(),{"family":self.family,"mission_sha256":identity(self.mission)}

    def step(self,action):
        if self.remaining<=0:
            raise ValueError("Episode has ended")
        action=np.asarray(action,dtype=float)
        if action.shape!=(self.action_size,) or not np.all(np.isfinite(action)) or np.any(np.abs(action)>1):
            raise ValueError("Actions must be bounded normalized parameter increments")
        for name,a in zip(self.names,action):
            lo,hi=self.bounds[name]
            self.parameters[name]=float(np.clip(self.parameters[name]+.18*(hi-lo)*a,lo,hi))
        if identity(self.mission)!=self.mission_hash:
            raise ValueError("Controlling mission changed during episode")
        self.current=self.evaluate(self.family,dict(self.parameters),copy.deepcopy(self.mission))
        self.remaining-=1
        valid=(eligible(self.current,self.mission,self.fixture)
               and self.current.get('family')==self.family
               and self.current.get('parameters')==self.parameters)
        if not valid:
            self.remaining=0
        done=self.remaining==0
        ratio=self.current.get("burned_block_kg",self.baseline["burned_block_kg"])/self.baseline["burned_block_kg"] if valid else None
        reward=(-ratio if valid else -1000.) if done else 0.
        return self.observation(),reward,done,False,{"fuel_ratio":ratio,"valid":valid,"constraint_penalty":0 if valid else -1000.}

class SchedulingEnv:
    """One signed pump link between two symmetric tank groups. Fixed geometry."""
    action_size=1
    def __init__(self,config,flight_model,reference_burn,fixture=False):
        if not fixture:
            raise TrainingBlocked("Physical scheduling adapter lacks independently validated aircraft evidence")
        if bool(config.get("fixture"))!=fixture or config.get("validated") is not True:
            raise TrainingBlocked("Fixed aircraft tank graph, pump limits, trim map and mission validation required")
        self.c=copy.deepcopy(config)
        self.flight_model=flight_model
        self.reference=finite(reference_burn,"reference burn",True)
        self.capacity=np.asarray(config["capacity_kg"],dtype=float)
        self.unusable=np.asarray(config["unusable_kg"],dtype=float)
        self.tank_x=np.asarray(config["tank_x_m"],dtype=float)
        self.initial=np.asarray(config["initial_kg"],dtype=float)
        if any(x.shape!=(2,) or not np.all(np.isfinite(x)) for x in (self.capacity,self.unusable,self.tank_x,self.initial)):
            raise ValueError("Two finite symmetric tank groups required")
        if np.any(self.unusable<0) or np.any(self.initial<self.unusable) or np.any(self.initial>self.capacity):
            raise ValueError("Initial tank loads violate capacity or unusable fuel")
        for name in ("empty_and_payload_kg","pump_mass_kg","pump_rate_kg_s","pump_energy_J_kg","fuel_energy_J_kg","dt_s"):
            finite(config[name],name,True)
        if not isinstance(config["delay_steps"],int) or config["delay_steps"]<1 or not config["phases"]:
            raise ValueError("At least one transfer delay step and a flight schedule are required")
        if sorted(config["feed_order"])!=[0,1] or finite(config["reserve_kg"],"reserve")<0:
            raise ValueError("Invalid feed order or reserve")

    def state(self):
        c=self.c
        base=c["empty_and_payload_kg"]+c["pump_mass_kg"]
        mass=base+float(self.fuel.sum())
        cg=(base*c["dry_cg_x_m"]+float(self.fuel@self.tank_x))/mass
        phase=c["phases"][min(self.i,len(c["phases"])-1)]
        remaining=c["phases"][self.i:]
        return {"phase":phase["phase"],"mass_kg":mass,"cg_x_m":cg,"tank_kg":self.fuel.tolist(),
                "altitude_m":phase["altitude_m"],"speed_m_s":phase["speed_m_s"],
                "remaining_s":len(remaining)*c["dt_s"],"remaining_route_m":sum(x["speed_m_s"]*c["dt_s"] for x in remaining),
                "pump_available":phase["pump_available"],"static_margin":self.last_physics.get("static_margin"),
                "trim_deg":self.last_physics.get("trim_deg"),"loads":self.last_physics.get("loads"),
                "margins":self.last_physics.get("margins"),"pending_commands":list(self.queue)}

    def observation(self):
        s=self.state()
        return np.array([self.i/len(self.c["phases"]),*(self.fuel/self.capacity),
                         (s["cg_x_m"]-self.c["dry_cg_x_m"])/5,s["mass_kg"]/1e5,s["altitude_m"]/11000,
                         s["speed_m_s"]/250,float(s["pump_available"]),s["static_margin"] or 0,
                         (s["trim_deg"] or 0)/10,*self.queue,1.],dtype=float)

    def reset(self,seed=None):
        self.fuel=self.initial.copy()
        self.i=0
        self.queue=[0.]*self.c["delay_steps"]
        self.burned=0.
        self.pump_joules=0.
        self.last_physics={}
        self.done=False
        return self.observation(),self.state()

    def step(self,action):
        if self.done:
            raise ValueError("Episode has ended")
        a=finite(float(np.asarray(action).reshape(1)[0]),"pump command")
        if abs(a)>1:
            raise ValueError("Pump command outside [-1,1]")
        c=self.c
        state=self.state()
        old_mass=float(self.fuel.sum())
        self.queue.append(a)
        applied=self.queue.pop(0)
        if not state["pump_available"]:
            applied=0.
        src,dst=(0,1) if applied>=0 else (1,0)
        moved=min(abs(applied)*c["pump_rate_kg_s"]*c["dt_s"],
                  self.fuel[src]-self.unusable[src],self.capacity[dst]-self.fuel[dst])
        self.fuel[src]-=moved
        self.fuel[dst]+=moved
        pump_energy=moved*c["pump_energy_J_kg"]
        self.pump_joules+=pump_energy
        self.last_physics=self.flight_model(self.state())
        valid=self.last_physics.get("valid") is True
        rate=finite(self.last_physics.get("fuel_kg_s",0),"engine flow")
        if rate<0:
            raise ValueError("Negative engine flow")
        burn=rate*c["dt_s"]+pump_energy/c["fuel_energy_J_kg"]
        if burn>float((self.fuel-self.unusable).sum()):
            valid=False
        if valid:
            remaining=burn
            for tank in c["feed_order"]:
                amount=min(remaining,self.fuel[tank]-self.unusable[tank])
                self.fuel[tank]-=amount
                remaining-=amount
            if remaining>1e-8 or abs(old_mass-float(self.fuel.sum())-burn)>1e-8:
                raise ValueError("Fuel mass conservation failed")
            self.burned+=burn
            self.last_physics=self.flight_model(self.state())
            valid=self.last_physics.get('valid') is True
        self.i+=1
        self.done=not valid or self.i==len(c["phases"])
        if self.done and float((self.fuel-self.unusable).sum())<c["reserve_kg"]:
            valid=False
        reward=((self.reference-self.burned)/self.reference if valid else -1000.) if self.done else 0.
        return self.observation(),reward,self.done,False,{**self.state(),"valid":valid,"transfer_kg":moved if applied>=0 else -moved,
            "transfer_rate_kg_s":(moved if applied>=0 else -moved)/c["dt_s"],"burn_step_kg":burn if valid else None,
            "burned_kg":self.burned,"pump_energy_J":self.pump_joules,"constraint_penalty":0 if valid else -1000.}
