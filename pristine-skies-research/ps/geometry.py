"""Parametric OpenVSP geometry and native mesh evidence."""
import math
from pathlib import Path
import numpy as np
from .core import ROOT,PROJECT,FOOTER,execute_script,finite,identity,digest,save,read

NAMES = ["Conventional swept wing", "Strut-braced wing", "Box wing",
         "Joined wing", "Blended wing body", "Annular wing"]
FAMILIES = {f"PS-RL-B{i:02d}":name for i,name in enumerate(NAMES)}
GEOMETRY_REVISION = "PS-GEOM-2-compgeom-before-export"
COMMON = {
    "span_m": (26.,42.,39.14), "area_m2": (155.,260.,207.9),
    "taper": (.20,.50,.25), "sweep_deg": (12.,38.,25.),
    "tip_twist_deg": (-3.,1.,-1.), "root_incidence_deg": (-1.,4.,2.),
    "tc": (.095,.16,.12), "cg_fraction_mac": (.12,.48,.24),
    "dihedral_deg": (0.,8.,5.), "body_length_m": (36.,43.,39.5),
    "body_diameter_m": (3.8,4.5,4.), "wing_x_m": (11.,17.,13.6982852588),
    "tail_area_m2": (22.,35.,28.), "tail_x_m": (32.,37.,34.),
}
EXTRA = [
    {},
    {"brace_eta": (.40,.70,.56), "brace_chord_m": (.5,1.4,.9), "brace_tc": (.09,.18,.12), "brace_incidence_deg": (-2.,2.,0.)},
    {"gap_m": (3.0,5.5,3.8), "stagger_m": (1.,5.,3.), "upper_fraction": (.40,.60,.5)},
    {"root_gap_m": (2.,4.,3.), "joint_x_offset_m": (4.,8.,6.), "aft_fraction": (.38,.58,.48)},
    {"center_half_width_m": (4.,7.,5.8), "center_length_m": (12.,18.,15.), "center_tc": (.15,.25,.20)},
    {"ring_diameter_m": (9.,17.,13.), "ring_chord_m": (4.,8.,6.), "ring_angle_deg": (-3.,3.,0.)}
]

def schema(family):
    i=list(FAMILIES).index(family)
    keys = COMMON if i < 5 else {"body_length_m":COMMON["body_length_m"],"body_diameter_m":COMMON["body_diameter_m"],"tc":COMMON["tc"]}
    if i==4:
        keys={k:v for k,v in keys.items() if k not in ("body_length_m","body_diameter_m","wing_x_m","dihedral_deg","tail_x_m","tail_area_m2")}
    if i in (2,3):
        keys={k:v for k,v in keys.items() if k not in ("dihedral_deg","tail_x_m","tail_area_m2")}
    return {**keys,**EXTRA[i]}

def parameters(family, overrides=None):
    bounds=schema(family)
    overrides=overrides or {}
    if set(overrides)-set(bounds):
        raise ValueError("Unsupported geometry parameters: "+str(sorted(set(overrides)-set(bounds))))
    result={}
    for name,(lo,hi,default) in bounds.items():
        v=finite(overrides.get(name,default),name)
        if not lo<=v<=hi:
            raise ValueError(f"{name} outside [{lo},{hi}]")
        result[name]=v
    return result

def pilot_variables(family):
    if family.endswith("05"):
        return ["ring_diameter_m","ring_chord_m","ring_angle_deg","tc","body_diameter_m","body_length_m"]
    split={"PS-RL-B02":"upper_fraction","PS-RL-B03":"aft_fraction","PS-RL-B04":"center_tc"}
    return ["span_m","sweep_deg",split.get(family,"taper"),"tip_twist_deg","tc","cg_fraction_mac"]

def planform(span,area,taper,kink=False):
    ys=[0.,.35*span/2,span/2] if kink else [0.,span/2]
    ratios=[1.,.60,taper] if kink else [1.,taper]
    c0=area/sum((b-a)*(c+d) for a,b,c,d in zip(ys,ys[1:],ratios,ratios[1:]))
    return ys,[c0*r for r in ratios]

def layout(family,p):
    i=list(FAMILIES).index(family)
    wings=[]
    def wing(name,y,c,x,z=0,sweep=0,dihedral=0,twist=None,thickness=None,origin_y=0,rotation=0,sym=True,control=False):
        wings.append(dict(name=name,y=y,chord=c,x=x,z=z,sweep=sweep,dihedral=dihedral,twist=twist or [0]*len(y),
                          tc=thickness or [p["tc"]]*len(y),origin_y=origin_y,rotation=rotation,sym=sym,control=control))
    joins=[]
    if i<5:
        span=p["span_m"]
        y,c=planform(span,p["area_m2"],p["taper"],i in (0,1))
        twist=[p["root_incidence_deg"]+(p["tip_twist_deg"]-p["root_incidence_deg"])*yy/y[-1] for yy in y]
        x=p.get("wing_x_m",5.)
    if i in (0,1):
        z=-1.3 if i==0 else 1.55
        wing("PS_MainWing",y,c,x,z,p["sweep_deg"],p["dihedral_deg"],twist)
        ty,tc=planform(11.2,p["tail_area_m2"],.40)
        wing("PS_HorizontalTail",ty,tc,p["tail_x_m"],1.2 if i==0 else 3.5,28,0,thickness=[.10,.10],control=True)
        wing("PS_VerticalTail",[0,4.6],[4.8,1.6],31,1.2,35,0,thickness=[.10,.10],rotation=90,sym=False)
        if i==1:
            eta=p["brace_eta"]; dy=eta*y[-1]; dx=dy*math.tan(math.radians(p["sweep_deg"]))
            attach_z=z+dy*math.tan(math.radians(p["dihedral_deg"])); dz=attach_z+1.3
            local_chord=float(np.interp(dy,y,c)); brace=p["brace_chord_m"]
            attach_x=x+.25*c[0]+dx-.25*local_chord+.35*local_chord
            start_x=x+1.3
            wing("PS_Brace",[0,dy],[brace,brace*.75],start_x,-1.3,
                 math.degrees(math.atan2(attach_x-start_x-.25*brace,dy)),math.degrees(math.atan2(dz,dy)),
                 [p["brace_incidence_deg"]]*2,[p["brace_tc"]]*2)
            joins.append("Brace quarter-chord endpoint intersects main-wing chord line by construction")
    elif i==2:
        yu,cu=planform(span,p["area_m2"]*p["upper_fraction"],p["taper"])
        yl,cl=planform(span,p["area_m2"]*(1-p["upper_fraction"]),p["taper"])
        gap=p["gap_m"]; stagger=p["stagger_m"]
        wing("PS_MainWing",yl,cl,x,-gap/2,p["sweep_deg"],0,[twist[0],twist[-1]])
        wing("PS_UpperWing",yu,cu,x+stagger,gap/2,p["sweep_deg"],0,[twist[0],twist[-1]],control=True)
        qshift=stagger+.25*(cu[0]-cl[0])
        tip_le=x+yl[-1]*math.tan(math.radians(p["sweep_deg"]))+.25*(cl[0]-cl[-1])
        for side in (-1,1):
            wing(f"PS_TipConnector_{side:+d}",[0,gap],[cl[-1],cu[-1]],tip_le,-gap/2,
                 math.degrees(math.atan2(qshift,gap)),0,origin_y=side*span/2,rotation=90,sym=False)
        joins.append("Two tip connectors match lower and upper wing quarter-chord joints")
    elif i==3:
        yf,cf=planform(span,p["area_m2"]*(1-p["aft_fraction"]),p["taper"])
        ya,ca=planform(span,p["area_m2"]*p["aft_fraction"],p["taper"])
        gap=p["root_gap_m"]; joint=x+.25*cf[0]+yf[-1]*math.tan(math.radians(p["sweep_deg"]))
        aft_le=joint+p["joint_x_offset_m"]-.25*ca[0]
        wing("PS_MainWing",yf,cf,x,-gap/2,p["sweep_deg"],math.degrees(math.atan2(gap/2,yf[-1])),[twist[0],twist[-1]])
        wing("PS_AftWing",ya,ca,aft_le,gap/2,-math.degrees(math.atan2(p["joint_x_offset_m"],ya[-1])),
             -math.degrees(math.atan2(gap/2,ya[-1])),[0,0],control=True)
        joins.append("Fore and aft quarter-chord endpoints meet at common tip nodes")
    elif i==4:
        yc=[0,p["center_half_width_m"],span/2]
        root=p["center_length_m"]
        tip_ratio=p["taper"]
        middle=(p["area_m2"]-yc[1]*root)/(yc[1]+(yc[2]-yc[1])*(1+tip_ratio))
        cc=[root,middle,middle*tip_ratio]
        wing("PS_MainWing",yc,cc,5.0,0,p["sweep_deg"],0,[twist[0],0,twist[-1]],
             [p["center_tc"],.16,p["tc"]],control=True)
        joins.append("Continuous centerbody and outer wing use shared cross sections")
    if i==5:
        span=p["ring_diameter_m"]; area=math.pi*span*p["ring_chord_m"]; mac=p["ring_chord_m"]; qx=14+.25*mac
        convention="Circumference times axial chord, geometric reference only"
    else:
        area=p["area_m2"]
        main=wings[0]; cy=main["y"]; cc=main["chord"]
        seg=[(b-a)*(c+d) for a,b,c,d in zip(cy,cy[1:],cc,cc[1:])]
        mac=sum(s*(2/3)*(c*c+c*d+d*d)/(c+d) for s,c,d in zip(seg,cc,cc[1:]))/sum(seg)
        moment_y=sum((b-a)*(a*(2*c+d)+b*(c+2*d))/3 for a,b,c,d in zip(cy,cy[1:],cc,cc[1:]))
        qx=main["x"]+.25*cc[0]+moment_y/sum(seg)*math.tan(math.radians(main["sweep"]))
        convention="Gross horizontal lifting area sum for box/joined, otherwise gross main wing"
    cg=qx+(p.get("cg_fraction_mac",.25)-.25)*mac
    return dict(wings=wings,joins=joins,Sref_m2=area,span_m=span,MAC_m=mac,aspect_ratio=span**2/area,
                mac_le_x_m=qx-.25*mac,cg_reference_x_m=cg,reference_convention=convention,axis="x aft, y starboard, z up; metres")

def parm(g,n,group,v):
    val=v if isinstance(v,str) else f"{v:.12g}"
    return f'SetParmVal({g},"{n}","{group}",{val});'

def wing_script(w,index,foil):
    g=f"w{index}"
    lines=[f'string {g}=AddGeom("WING","");SetGeomName({g},"{w["name"]}");']
    for _ in range(len(w["y"])-2):
        lines.append(f'InsertXSec({g},1,XS_FOUR_SERIES);')
    for k,value in {"X_Rel_Location":w["x"],"Y_Rel_Location":w["origin_y"],"Z_Rel_Location":w["z"],"X_Rel_Rotation":w["rotation"]}.items():
        lines.append(parm(g,k,"XForm",value))
    lines += [parm(g,"Sym_Planar_Flag","Sym",2 if w["sym"] else 0),parm(g,"Tess_W","Shape",33),
              parm(g,"CapUMinOption","EndCap",1),parm(g,"CapUMaxOption","EndCap",1),
              parm(g,"RelativeTwistFlag","WingGeom",0),parm(g,"RelativeDihedralFlag","WingGeom",0)]
    for j,(a,b) in enumerate(zip(w["y"],w["y"][1:]),1):
        lines.append(f'SetDriverGroup({g},{j},SPAN_WSECT_DRIVER,ROOTC_WSECT_DRIVER,TIPC_WSECT_DRIVER);')
        settings={"Span":(b-a)/math.cos(math.radians(w["dihedral"])),"Root_Chord":w["chord"][j-1],
                  "Tip_Chord":w["chord"][j],"Sweep":w["sweep"],"Sweep_Location":.25,"Dihedral":w["dihedral"],"SectTess_U":9}
        lines.extend(parm(g,k,f"XSec_{j}",v) for k,v in settings.items());lines.append("Update();")
    for j,(tc,twist) in enumerate(zip(w["tc"],w["twist"])):
        surf=f"GetXSecSurf({g},0)"
        if foil and w["name"]=="PS_MainWing":
            lines.append(f'ChangeXSecShape({surf},{j},XS_FILE_AIRFOIL);ReadFileAirfoil(GetXSec({surf},{j}),"{foil.as_posix()}");')
        else:
            lines.append(f'ChangeXSecShape({surf},{j},XS_FOUR_SERIES);')
            lines.append("Update();")
            lines.append(parm(g,"Camber",f"XSecCurve_{j}",0))
            lines.append(parm(g,"ThickChord",f"XSecCurve_{j}",tc))
        lines.extend(["Update();",parm(g,"Twist",f"XSec_{j}",twist),parm(g,"Twist_Location",f"XSec_{j}",.25)])
    lines.append(f'SetSetFlag({g},9,true);Update();')
    return lines

def fuselage_script(p):
    lines=['string body=AddGeom("FUSELAGE","");SetGeomName(body,"PS_Fuselage");',
           parm("body","Length","Design",p["body_length_m"]),parm("body","Tess_W","Shape",33)]
    for j,x in enumerate([0,.13,.49,.86,1]):
        lines.append(parm("body","XLocPercent",f"XSec_{j}",x))
        if j in (1,2,3):
            scale={1:.91,2:1,3:.84}[j]
            lines.append(f'ChangeXSecShape(GetXSecSurf(body,0),{j},XS_ELLIPSE);SetXSecWidthHeight(GetXSec(GetXSecSurf(body,0),{j}),{p["body_diameter_m"]*scale},{p["body_diameter_m"]*scale*1.05});')
    lines.append("Update();")
    return lines

def model_script(family,p,geo,folder):
    lines=['void main(){Print("VERSION "+GetVSPVersion());']
    i=list(FAMILIES).index(family)
    if i!=4:
        lines.extend(fuselage_script(p))
    if i==5:
        lines+=['string ring=AddGeom("BODYOFREVOLUTION","");SetGeomName(ring,"PS_AnnularWing");ChangeBORXSecShape(ring,XS_FOUR_SERIES);',
                parm("ring","Mode","Design","BOR_FLOWTHROUGH"),parm("ring","Diameter","Design",p["ring_diameter_m"]),
                parm("ring","Angle","Design",p["ring_angle_deg"]),parm("ring","Chord","XSecCurve",p["ring_chord_m"]),
                parm("ring","Camber","XSecCurve",0),parm("ring","ThickChord","XSecCurve",p["tc"]),parm("ring","X_Rel_Location","XForm",14)]
        r=p["ring_diameter_m"]/2
        support=dict(name="PS_RingSupports",y=[0,r],chord=[1.3,1.1],x=15.5,z=0,sweep=0,dihedral=0,twist=[0,0],tc=[.14,.14],origin_y=0,rotation=0,sym=True)
        lines.extend(wing_script(support,0,None))
    else:
        foil=None
        if i in (0,1):
            source=PROJECT/"02_Data_and_Sources/airfoil/sc20412_selig.dat"
            rows=[]
            for line in source.read_text().splitlines():
                try:
                    x,z=map(float,line.split())
                except ValueError:
                    continue
                rows.append(f"{x:.10f} {z*p['tc']/.12:.10f}")
            folder.mkdir(parents=True,exist_ok=True)
            foil=folder/"section.dat"
            foil.write_text("SC(2)-0412 scaled thickness study\n"+"\n".join(rows)+"\n")
        for j,w in enumerate(geo["wings"]):
            lines.extend(wing_script(w,j,foil))
    for side in (-1,1):
        g="nacP" if side==1 else "nacS"
        lines.append(f'string {g}=AddGeom("POD","");SetGeomName({g},"PS_Nacelle_{side:+d}");')
        lines.extend([parm(g,"Length","Design",3.8),parm(g,"FineRatio","Design",2.45),
                      parm(g,"X_Rel_Location","XForm",17 if i!=4 else 13),
                      parm(g,"Y_Rel_Location","XForm",side*(4.6 if i!=5 else 1.7)),
                      parm(g,"Z_Rel_Location","XForm",-1.5 if i!=4 else 1.15)])
    lines.extend(["Update();",
        f'WriteVSPFile("{(folder/"model.vsp3").as_posix()}",SET_ALL);',
        f'SetComputationFileName(COMP_GEOM_CSV_TYPE,"{(folder/"comp_geom.csv").as_posix()}");',
        'string mesh=ComputeCompGeom(SET_ALL,false,COMP_GEOM_CSV_TYPE);',
        'array<double>@ wet=GetDoubleResults(FindLatestResultsID("Comp_Geom"),"Wet_Area");',
        'double total=0;for(uint i=0;i<wet.length();i++)total+=wet[i];Print("WET_M2 "+total);',
        'DeleteGeom(mesh);Update();',
        f'ExportFile("{(folder/"native.stl").as_posix()}",SET_ALL,EXPORT_STL);',
        FOOTER])
    return "\n".join(lines)

def triangles(path):
    points=[]
    for line in Path(path).read_text(errors="replace").splitlines():
        parts=line.split()
        if len(parts)==4 and parts[0]=="vertex":
            points.append([float(x) for x in parts[1:]])
    if len(points)%3 or not points:
        raise ValueError("STL did not contain complete ASCII triangles")
    return np.asarray(points).reshape(-1,3,3)

def build(family,params,folder):
    folder=Path(folder).resolve()
    p=parameters(family,params); g=layout(family,p)
    if (folder/"geometry.json").exists():
        old=read(folder/"geometry.json")
        if old.get("geometry_revision")!=GEOMETRY_REVISION:
            raise ValueError("Geometry revision changed; use a new output folder")
        if old["parameters"]!=p or old["family"]!=family:
            raise ValueError("Geometry folder identity mismatch")
        for filename,checksum in old["file_hashes"].items():
            if digest(folder/filename)!=checksum:
                raise ValueError("Geometry cache artifact changed")
        return old
    execution,log=execute_script(model_script(family,p,g,folder),folder)
    if execution["status"]!="completed":
        raise ValueError("Native geometry failure: "+str(folder/"console.log"))
    tri=triangles(folder/"native.stl")
    areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    coords=tri.reshape(-1,3)
    if not np.all(np.isfinite(coords)) or not np.any(areas>0):
        raise ValueError("Invalid native surface coordinates")
    wet=next((float(line.strip().split()[1]) for line in log.splitlines() if line.strip().startswith("WET_M2 ")),None)
    metadata={"geometry_revision":GEOMETRY_REVISION,"family":family,"family_name":FAMILIES[family],"parameters":p,"reference":g,
              "model":str(folder/"model.vsp3"),"stl":str(folder/"native.stl"),"model_sha256":digest(folder/"model.vsp3"),
              "parameter_sha256":identity(p),"execution":execution,"wetted_area_m2":wet,
              "native_bounds_m":[coords.min(axis=0).tolist(),coords.max(axis=0).tolist()],
              "triangles":len(tri),"degenerate_triangles":int(np.sum(areas<1e-12)),
              "geometry_status":"Native surface generated and triangulated",
              "interference_status":"Component intersections and structural joint continuity require engineering review",
              "file_hashes":{n:digest(folder/n) for n in ["model.vsp3","native.stl","comp_geom.csv","reproduce.vspscript","section.dat"] if (folder/n).is_file()}}
    save(folder/"geometry.json",metadata)
    return metadata
