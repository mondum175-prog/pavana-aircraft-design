"""Native aerodynamics, structural diagnostics, and common-mission accounting."""
import math
import shutil
import time
from pathlib import Path
from .core import ROOT,LEGACY,PROJECT,VSP,FOOTER,execute_script,read,save,digest,identity,legacy,code_hash
from .geometry import build,parameters,parm

class BudgetExhausted(RuntimeError):
    pass

class Budget:
    def __init__(self, seconds, calls, per_call=100):
        if not math.isfinite(seconds) or seconds<=0 or not isinstance(calls,int) or isinstance(calls,bool) or calls<0 or not math.isfinite(per_call) or per_call<=0:
            raise ValueError('Positive finite time limits and nonnegative integer call limit required')
        self.end=time.monotonic()+seconds
        self.limit=calls
        self.used=0
        self.per_call=per_call

    def remaining(self):
        return max(0,self.end-time.monotonic())

    def take(self):
        if self.used>=self.limit or self.remaining()<1:
            raise BudgetExhausted("Native aerodynamic call or wall-time budget reached")
        if shutil.disk_usage(ROOT).free < 2*1024**3:
            raise BudgetExhausted("2 GiB free disk reserve reached")
        self.used+=1
        return min(self.per_call,self.remaining())

def atmosphere(altitude_m,mach):
    if not 0<=altitude_m<=11000 or not 0<mach<1:
        raise ValueError("ISA troposphere and subsonic study domain only")
    temperature=288.15-.0065*altitude_m
    pressure=101325*(temperature/288.15)**(9.80665/(287.05287*.0065))
    density=pressure/(287.05287*temperature)
    speed=mach*math.sqrt(1.4*287.05287*temperature)
    viscosity=1.458e-6*temperature**1.5/(temperature+110.4)
    return dict(temperature_K=temperature,density_kg_m3=density,speed_m_s=speed,
                viscosity_Pa_s=viscosity,mach=mach,altitude_m=altitude_m)

def payload(m):
    return m["passengers"]*(m["passenger_kg"]+m["baggage_kg_per_passenger"])+m["additional_payload_kg"]

def intensity(burned_kg,m):
    return 1e6*burned_kg/(payload(m)*m["range_m"])

def native_point(geometry,mission,alpha,control,folder,budget,mesh=(7,17),cg_x_m=None):
    legacy()
    from runner import history,screen
    folder=Path(folder).resolve()
    ref=geometry["reference"]
    air=atmosphere(mission["altitude_m"],mission["mach"])
    cg=ref["cg_reference_x_m"] if cg_x_m is None else cg_x_m
    model=Path(geometry["model"]).as_posix()
    lines=[f'void main(){{ReadVSPFile("{model}");Print("VERSION "+GetVSPVersion());',
           'array<string>@ geoms=FindGeoms();for(uint i=0;i<geoms.length();i++){string g=geoms[i];',
           'if(GetGeomTypeName(g)!="Wing")continue;array<string>@ ids=GetGeomParmIDs(g);',
           'for(uint j=0;j<ids.length();j++){string name=GetParmName(ids[j]);',
           f'if(name=="SectTess_U")SetParmVal(ids[j],{mesh[0]});if(name=="Tess_W")SetParmVal(ids[j],{mesh[1]});',
           f'if(name=="Twist" && GetGeomName(g)=="PS_HorizontalTail")SetParmVal(ids[j],{control});',
           '}}Update();',
           f'WriteVSPFile("{(folder/"trimmed.vsp3").as_posix()}",SET_ALL);SetVSP3FileName("{(folder/"point.vsp3").as_posix()}");']
    for analysis in ("VSPAEROComputeGeometry","VSPAEROSweep"):
        lines.append(f'SetAnalysisInputDefaults("{analysis}");')
        integers={"GeomSet":-1,"ThinGeomSet":9,"Symmetry":0}
        doubles={}
        if analysis=="VSPAEROSweep":
            integers.update(RefFlag="MANUAL_REF",NCPU=2,WakeNumIter=64,NumWakeNodes=8,
                            FixedWakeFlag=0,AlphaNpts=1,BetaNpts=1,MachNpts=1,ReCrefNpts=1)
            re=air["density_kg_m3"]*air["speed_m_s"]*ref["MAC_m"]/air["viscosity_Pa_s"]
            doubles=dict(Sref=ref["Sref_m2"],bref=ref["span_m"],cref=ref["MAC_m"],Xcg=cg,Ycg=0,Zcg=0,
                         AlphaStart=alpha,AlphaEnd=alpha,BetaStart=0,BetaEnd=0,MachStart=mission["mach"],MachEnd=mission["mach"],
                         ReCref=re,ReCrefEnd=re,Rho=air["density_kg_m3"],Vinf=air["speed_m_s"],WakeRelax=.5)
        for name,value in integers.items():
            lines.append(f'SetIntAnalysisInput("{analysis}","{name}",array<int>={{ {value} }});')
        for name,value in doubles.items():
            lines.append(f'SetDoubleAnalysisInput("{analysis}","{name}",array<double>={{ {value:.14g} }});')
        if analysis=="VSPAEROComputeGeometry":
            lines.append(f'ExecAnalysis("{analysis}");')
        else:
            lines.append(f'string r=ExecAnalysis("{analysis}");WriteResultsCSVFile(r,"{(folder/"native_results.csv").as_posix()}");')
    lines.append(FOOTER)
    timeout=budget.take()
    execution,_=execute_script("\n".join(lines),folder,timeout)
    result=dict(execution,history_accepted=False,cl=None,cmy=None,cdiw=None,alpha_deg=alpha,incidence_deg=control,
                mesh=list(mesh),cg_x_m=cg,flight=air,model_path=str(folder/"trimmed.vsp3"),folder=str(folder))
    try:
        if execution["status"]!="completed":
            raise ValueError("Native analysis failed or timed out")
        files=list(folder.glob("*.history"))
        if len(files)!=1:
            raise ValueError("Expected one native history")
        rows=history(files[0])
        check=screen(rows)
        tests={k:v for k,v in check.get("checks",{}).items() if k not in ("lift_residual","moment_residual")}
        result["history_accepted"]=bool(tests) and all(tests.values())
        result["screen"]=check
        for key,field in [("cl","CLtot"),("cmy","CMytot"),("cdiw","CDiw")]:
            value=rows[-1][field]
            result[key]=value if math.isfinite(value) else None
        if not result["history_accepted"]:
            result["error"]="History screen failed: "+str([k for k,v in tests.items() if not v])
    except (ValueError,KeyError,IndexError,StopIteration) as exc:
        result["error"]=str(exc)
    save(folder/"point.json",result)
    return result

def parasite(geometry,mission,folder,budget):
    # The native legacy helper binds area to a historical model. Use its
    # fully turbulent conventions with this geometry's explicit reference area.
    air=atmosphere(mission["altitude_m"],mission["mach"])
    folder=Path(folder).resolve()
    model=Path(geometry["model"]).as_posix()
    code=[f'void main(){{ReadVSPFile("{model}");array<string>@ gs=FindGeoms();',
          'for(uint i=0;i<gs.length();i++){SetParmVal(gs[i],"PercLam","ParasiteDragProps",0);',
          'if(GetGeomTypeName(gs[i])=="Wing")SetParmVal(gs[i],"FFWingEqnType","ParasiteDragProps",FF_W_SCHEMENSKY_4_SERIES_AF);',
          'else SetParmVal(gs[i],"FFBodyEqnType","ParasiteDragProps",FF_B_HOERNER_STREAMBODY);}',
          'Update();SetAnalysisInputDefaults("ParasiteDrag");']
    inputs=dict(GeomSet=0,LengthUnit="LEN_M",AltLengthUnit="PD_UNITS_METRIC",VelocityUnit="V_UNIT_M_S",
                FreestreamPropChoice="ATMOS_TYPE_US_STANDARD_1976",RefFlag="MANUAL_REF",TurbCfEqnChoice="CF_TURB_SCHLICHTING_COMPRESSIBLE",RecomputeGeom=1)
    for k,v in inputs.items():
        code.append(f'SetIntAnalysisInput("ParasiteDrag","{k}",array<int>={{ {v} }});')
    for k,v in dict(Sref=geometry["reference"]["Sref_m2"],Altitude=mission["altitude_m"],Vinf=air["speed_m_s"],DeltaTemp=0).items():
        code.append(f'SetDoubleAnalysisInput("ParasiteDrag","{k}",array<double>={{ {v:.14g} }});')
    code.extend([f'SetStringAnalysisInput("ParasiteDrag","FileName",array<string>={{"{(folder/"components.csv").as_posix()}"}});',
                 f'string r=ExecAnalysis("ParasiteDrag");WriteResultsCSVFile(r,"{(folder/"native_results.csv").as_posix()}");',FOOTER])
    execution,_=execute_script("\n".join(code),folder,budget.take())
    import csv
    value=None
    if execution["status"]=="completed" and (folder/"native_results.csv").exists():
        with (folder/"native_results.csv").open(newline="") as f:
            rows={r[0].strip():r[1:] for r in csv.reader(f) if r}
        try:
            candidate=float(rows["Geom_CD_Total"][0])
            if math.isfinite(candidate) and candidate>0:
                value=candidate
        except (ValueError,KeyError,IndexError):
            pass
    return dict(execution,cd0=value,basis="Fully turbulent OpenVSP build-up. 5% added once for unresolved junction allowance. Wave drag unresolved.")

def run_aero(geometry,mission,folder,budget,level,targets=(.2,.35,.55),mesh=(7,17),seeds=None,trim_recovery=False):
    legacy()
    from campaign import trim
    family=geometry["family"]
    if family.endswith("05"):
        return {"status":"Unsupported method","reason":"Annular lifting circulation, internal flow and closed trailing wake unvalidated"}
    air=atmosphere(mission["altitude_m"],mission["mach"])
    folder=Path(folder)
    result={"status":"Estimated","level":level,"points":[],"cases":[],"flight":air,"mesh":list(mesh),"polar":None,
            "method":"Single interacting thin-surface VSPAERO analysis with all lifting surfaces in one set",
            "domain":"Attached small-angle potential flow diagnostic. Cruise Mach .78 has unresolved shock/wave drag. Re recorded as condition; inviscid lift has no viscous Re response.",
            "omissions":["body and thrust moments","separation and stall","wave drag","validated control authority","viscous interference"]}
    calls=0
    def sample(a,d):
        nonlocal calls
        calls+=1
        return native_point(geometry,mission,a,d,folder/f"point-{calls:03d}",budget,mesh)
    try:
        if family not in ("PS-RL-B00","PS-RL-B01"):
            point=sample(2.,0.)
            result["points"].append(point)
            result.update(status="Unverified",reason="Interacting diagnostic at fixed controls; architecture-specific trim mapping unresolved")
            return result
        alpha,control=-.35,-.65
        for i,target in enumerate(targets):
            if seeds:
                alpha,control=seeds[i]
            if trim_recovery:
                from repair_solver import trim as recover_trim
                case=recover_trim(sample,target,alpha,control)
            else:
                case=trim(sample,target,alpha,control,max_steps=4)
            case["target_cl"]=target
            result["cases"].append(case)
            if not case["accepted"]:
                result.update(status="Unverified",reason=case["reason"])
                return result
            point=case["point"]
            result["points"].append(point)
            alpha,control=point["alpha_deg"],point["incidence_deg"]
        par=parasite(geometry,mission,folder/"parasite",budget)
        result["parasite"]=par
        if par["cd0"] is None:
            result.update(status="Unverified",reason="Parasite calculation unavailable")
            return result
        for point,target in zip(result["points"],targets):
            point["cd_total"]=point["cdiw"]+1.05*par["cd0"]
            point["ld"]=point["cl"]/point["cd_total"]
            point["lift_residual"]=point["cl"]-target
            point["pitch_residual"]=point["cmy"]
            point["cg_percent_mac"]=100*(point["cg_x_m"]-geometry["reference"]["mac_le_x_m"])/geometry["reference"]["MAC_m"]
            point["control_distance_to_bound_deg"]=6-abs(point["incidence_deg"])
        if len(targets)>1:
            result["polar"]={"contiguous":True,"points":[{"cl":x["cl"],"cd_total":x["cd_total"],"accepted":True} for x in result["points"]]}
        if level=="full":
            base=result["points"][1]
            perturbed=sample(base["alpha_deg"]+.2,base["incidence_deg"])
            if perturbed["history_accepted"] and abs(perturbed["cl"]-base["cl"])>1e-5:
                dcm_dcl=(perturbed["cmy"]-base["cmy"])/(perturbed["cl"]-base["cl"])
                result["stability"]={"neutral_point_x_m":base["cg_x_m"]-dcm_dcl*geometry["reference"]["MAC_m"],
                    "static_margin_fraction_mac":-dcm_dcl,"method":"Fixed-control forward difference of CMy versus CL",
                    "status":"Estimated lifting surfaces only; dynamic stability and control authority unresolved"}
    except BudgetExhausted as exc:
        result.update(status="Budget held",reason=str(exc))
    return result

def structure_and_mission(g,mission,aero,folder):
    legacy()
    from verification.geometry import sample_native,fit_sections,loft,export_obj
    from verification.structures import size_box,native_load_shape
    from verification.mass import coupled
    if not g["reference"]["wings"]:
        return {"status":"Unverified","reason":"Annular structural load path and tank packaging unavailable"}
    cfg=read(LEGACY/"config.json")
    native=sample_native(cfg,g["model"],folder/"native_sections",stations=41,perimeter=200)
    sections=fit_sections(native)
    export_obj(folder/"outer_box.obj",loft([s["ring"] for s in sections]))
    shape=None
    if aero.get("points") and aero["points"][0].get("history_accepted") and g["family"] in ("PS-RL-B00","PS-RL-B01"):
        point=min(aero["points"],key=lambda pt:abs(pt["cl"]-.35))
        lods=list(Path(point["folder"]).glob("*.lod"))
        if len(lods)==1:
            try:
                shape=native_load_shape(lods[0],point["cl"],g["reference"]["Sref_m2"])
            except ValueError:
                pass
    material={"density_kg_m3":mission['structure']['density_kg_m3'],
              "E_Pa":mission['structure']['E_Pa'],
              "normal_allowable_Pa":mission['structure']['normal_screen_Pa'],
              "shear_allowable_Pa":mission['structure']['shear_screen_Pa']}
    settings={"ultimate_factor":mission['structure']['ultimate_factor'],
              "systems_displacement_fraction":mission['fuel_assumptions']['systems_volume_fraction'],
              "unusable_fuel_fraction":mission['fuel_assumptions']['unusable_liquid_fraction'],
              "expansion_fraction":mission['fuel_assumptions']['expansion_fraction']}
    structure=size_box(sections,90000,shape,material,settings)
    out={"status":"Estimated","box":structure,"minimum_sampled_clearance_m":min(s["minimum_clearance_m"] for s in sections),
         "load_basis":"Native sampled lifting load" if shape else "Assumed elliptic diagnostic load",
         "mission":None,"coupled":None}
    if structure["screen_pass"]:
        export_obj(folder/"inner_box.obj",loft(structure["inner_rings"]))
    if g["family"]=="PS-RL-B00" and aero.get("polar"):
        inputs=read(LEGACY/"inputs/v3_study_inputs.json")["A"]["mass"]
        inputs['material']=material
        inputs['sizing']=settings
        p=g["parameters"]
        for component in inputs["nonwing_components"]:
            component["x_m"]*=p["body_length_m"]/39.5
            name=component["id"]
            if name=="tail_structure":
                component["x_m"]=p["tail_x_m"]+1.5
                component["mass_kg"]*=p["tail_area_m2"]/28
            if name in ("pressurized_body_skin","body_frames_stringers_joints"):
                component["mass_kg"]*=p["body_diameter_m"]*p["body_length_m"]/(4*39.5)
        inputs["payload_cases"]=[dict(id="nominal",mass_kg=payload(mission),x_m=p["body_length_m"]/2,basis="Lumped cabin payload assumption")]
        inputs["fuel_density_kg_m3"]=mission["fuel_density_kg_m3"]
        air=atmosphere(mission["altitude_m"],mission["mach"])
        inputs["mission_constants"]=dict(payload_kg=payload(mission),range_nmi=mission["range_m"]/1852,
            climb_distance_nmi=mission["climb_distance_m"]/1852,descent_distance_nmi=mission["descent_distance_m"]/1852,
            alternate_nmi=mission["diversion_m"]/1852,hold_minutes=mission["hold_s"]/60,climb_mass_fraction=mission["climb_mass_fraction"],
            descent_mass_fraction=mission["descent_mass_fraction"],contingency_fraction=mission["contingency_fraction"],
            taxi_fuel_kg=mission["taxi_kg"],rho_kg_m3=air["density_kg_m3"],speed_m_s=air["speed_m_s"],
            tsfc_kg_N_s=mission["propulsion"]["tsfc_kg_N_s"],available_cruise_thrust_N=mission["propulsion"]["assumed_installed_cruise_thrust_N"])
        out["coupled"]=coupled(sections,shape,inputs,g["reference"]["Sref_m2"],aero["polar"])
        out["mission"]=out["coupled"].get("mission")
        if out["mission"]:
            out["mission"]["kg_fuel_per_tonne_km"]=intensity(out["mission"]["burned_block_fuel_kg"],mission)
    save(folder/"sizing.json",out)
    return out

def evaluate(family,params,mission,budget,level="screen",seed=None,experiment="candidate",refine=False):
    if level not in ('screen','native','full'):
        raise ValueError('Unsupported evaluation fidelity')
    p=parameters(family,params)
    code=code_hash()
    legacy_paths=["runner.py","campaign.py","mission.py","native.py","verification/geometry.py","verification/structures.py","verification/mass.py","box_sections.py","inputs/v3_study_inputs.json"]
    dependencies={n:digest(LEGACY/n) for n in legacy_paths}
    dependencies["airfoil"]=digest(PROJECT/"02_Data_and_Sources/airfoil/sc20412_selig.dat")
    solver={n:digest(VSP/n) for n in ("vspscript.exe","vspaero.exe")}
    inputs=dict(family=family,parameters=p,mission=mission,level=level,refine=refine,seed=seed,experiment=experiment,code=code,
                solver=solver,dependencies=dependencies,solver_settings={"mesh":[7,17],"wake":64,"control_bounds_deg":[-6,6],"call_timeout_s":budget.per_call})
    eid=identity(inputs)
    root=ROOT/"artifacts/evaluations"/eid[:20]
    if (root/"result.json").exists():
        result=read(root/"result.json")
        if result["evaluation_id"]!=eid:
            raise ValueError("Evaluation cache identity mismatch")
        for rel,checksum in result["artifact_hashes"].items():
            if digest(root/rel)!=checksum:
                raise ValueError("Evaluation cache checksum mismatch")
        return result
    attempt=root/str(time.time_ns())
    attempt.mkdir(parents=True)
    before=budget.used
    started=time.monotonic()
    result={"evaluation_id":eid,"design_id":family+"-"+identity(p)[:10],"parent_id":family,"family":family,"inputs":inputs,
            "fidelity":level,"verified_feasible":False,"training_eligible":False,"reward":None,"geometry":None,"aero":None,
            "sizing":None,"mesh_refinement":None,"status":"Unverified","error":None,
            "unresolved":["full geometry integration","complete structures and load cases","validated propulsion","field lengths and MLW",
                          "CG and control envelope","wave drag and viscous validity","flutter","fatigue and damage tolerance"]}
    try:
        if budget.remaining()<1:
            raise BudgetExhausted("Overall pilot wall-time budget reached")
        if shutil.disk_usage(ROOT).free<2*1024**3:
            raise BudgetExhausted('2 GiB free disk reserve reached before geometry generation')
        g=build(family,p,attempt/"geometry")
        result["geometry"]=g
        extent=g['native_bounds_m'][1][1]-g['native_bounds_m'][0][1]
        result['geometry_constraints']={'native_span_m':extent,'span_limit_m':mission['span_limit_m'],
                                        'span_screen_pass':extent<=mission['span_limit_m']+1e-6}
        if not result['geometry_constraints']['span_screen_pass']:
            raise ValueError(f"Native geometry span {extent:.6f} m exceeds {mission['span_limit_m']} m")
        aero={"status":"Not evaluated","reason":"Analytical/geometry screening level"}
        if level!="screen":
            aero=run_aero(g,mission,attempt/"aero",budget,level,targets=(.35,) if level=="native" else (.2,.35,.55))
        result["aero"]=aero
        if level=="full":
            result["sizing"]=structure_and_mission(g,mission,aero,attempt/"structures")
        if refine and aero.get("polar"):
            seeds=[(x["alpha_deg"],x["incidence_deg"]) for x in aero["points"]]
            fine=run_aero(g,mission,attempt/"fine",budget,"refinement",mesh=(13,33),seeds=seeds)
            result["mesh_refinement"]=fine
            if fine.get("polar"):
                fine["relative_drag_changes"]=[abs(a["cdiw"]-b["cdiw"])/abs(b["cdiw"]) for a,b in zip(aero["points"],fine["points"])]
                finer=run_aero(g,mission,attempt/"finest",budget,"refinement",mesh=(19,49),seeds=[(x["alpha_deg"],x["incidence_deg"]) for x in fine["points"]])
                fine["finest"]=finer
        result["status"]="Completed study" if aero["status"]!="Budget held" else "Budget held"
    except (BudgetExhausted,ValueError,OSError,KeyError) as exc:
        result["error"]=str(exc)
        result["status"]="Budget held" if isinstance(exc,BudgetExhausted) else "Evaluation failed"
    result["runtime_s"]=time.monotonic()-started
    result["solver_calls"]=budget.used-before
    result["attempt"]=str(attempt)
    result["artifact_hashes"]={x.relative_to(root).as_posix():digest(x) for x in attempt.rglob("*") if x.is_file()}
    save(attempt/"evaluation.json",result)
    if result["status"]!="Budget held":
        save(root/"result.json",result)
    return result
