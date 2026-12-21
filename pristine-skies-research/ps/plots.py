"""Scientific figures from native geometry and recorded evaluation outputs."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .core import ROOT,read
from .geometry import FAMILIES,triangles

def geometry_views(model,output,overlay=None):
    tri=triangles(model["stl"])
    other=triangles(overlay["stl"]) if overlay else None
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    bases=[("Top",[1,0,0],[0,1,0]),("Front",[0,1,0],[0,0,1]),
           ("Side",[1,0,0],[0,0,1]),("Oblique",[-.48,.88,0],[-.40,-.22,.89])]
    for ax,(name,u,v) in zip(list(axes.flat)[:3],bases[:3]):
        for mesh,color,alpha in [(other,"#E58B26",.30),(tri,"#28799C",.55)]:
            if mesh is None:
                continue
            pts=np.stack([mesh@u,mesh@v],axis=-1)
            ax.add_collection(PolyCollection(pts,facecolor=color,edgecolor="none",alpha=alpha))
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_title(name)
        ax.set_xlabel("Projected distance [m]")
        ax.set_ylabel("Projected distance [m]")
        ax.grid(alpha=.15)
    axes[1,1].remove()
    ax=fig.add_subplot(2,2,4,projection='3d',proj_type='persp')
    for mesh,color,alpha in [(other,'#E58B26',.25),(tri,'#28799C',.75)]:
        if mesh is not None:
            ax.add_collection3d(Poly3DCollection(mesh,facecolor=color,edgecolor='none',alpha=alpha))
    coords=tri.reshape(-1,3)
    lower,upper=coords.min(axis=0),coords.max(axis=0)
    ax.set(xlim=(lower[0],upper[0]),ylim=(lower[1],upper[1]),zlim=(lower[2],upper[2]),
           xlabel='x [m]',ylabel='y [m]',zlabel='z [m]',title='Perspective')
    ax.set_box_aspect(np.maximum(upper-lower,1))
    ax.view_init(elev=24,azim=-125)
    fig.suptitle(model["family"]+" · "+model["family_name"]+"\nGeometry views"+(" · orange variant" if other is not None else ""))
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=145)
    plt.close(fig)

def plot_scheduling(record,output):
    trace=record["heldout_trace"]
    t=np.arange(1,len(trace)+1)*8
    fig,ax=plt.subplots(3,1,figsize=(8,7),sharex=True,layout="constrained")
    tanks=np.array([row["tank_kg"] for row in trace])
    for j in range(2):
        ax[0].plot(t,tanks[:,j],marker="o",label=f"Tank group {j+1}")
    ax[0].legend()
    ax[0].set_ylabel("Fuel [kg]")
    ax[1].step(t,[r["transfer_rate_kg_s"] for r in trace],where="post",color="#28799C")
    ax[1].set_ylabel("Transfer [kg/s]")
    ax[2].plot(t,[r["cg_x_m"] for r in trace],label="CG",color="#28799C")
    ax[2].set_ylabel("CG [m]")
    ax[2].set_xlabel("Time [min]")
    y=ax[2].twinx()
    y.plot(t,[r["trim_deg"] for r in trace],label="Trim",color="#D87231")
    y.set_ylabel("Trim [deg]",color="#D87231")
    fig.suptitle("Fuel transfer and CG evolution · software fixture")
    fig.savefig(output,dpi=145)
    plt.close(fig)

def plot_learning(result,output):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for r in result["records"]:
        calls=np.cumsum([x["evaluations"] for x in r["training"]])
        axes[0].plot(calls,[x["reward"] for x in r["training"]],label=str(r["seed"]))
    axes[0].set(xlabel="Model calls",ylabel="Training episode reward")
    axes[0].legend(title="Seed")
    methods=["REINFORCE","Random","CMA-ES","Reference"] if result["kind"]=="design" else ["REINFORCE","No transfer","Deterministic"]
    for x,r in enumerate(result["records"]):
        values=[r["heldout_reward"]]
        if result["kind"]=="design":
            values.extend([-r["direct"][m]["heldout_ratio"] for m in ("random","CMA-ES")])
            values.append(-1.)
        else:
            values.extend([r["policies"][m]["reward"] for m in ("no transfer","deterministic")])
        axes[1].scatter(np.arange(len(methods))+(x-1)*.06,values,label=str(r["seed"]))
    axes[1].set_xticks(range(len(methods)),methods,rotation=15)
    axes[1].set_ylabel("Held-out episode reward")
    fig.suptitle(result["kind"].title()+" optimization · software fixture")
    fig.savefig(output,dpi=145)
    plt.close(fig)

def all_plots(name="initial"):
    folder=ROOT/"artifacts/figures"
    folder.mkdir(parents=True,exist_ok=True)
    for family in FAMILIES:
        model=read(ROOT/"artifacts/baselines_v2"/family/"geometry.json")
        geometry_views(model,folder/(family+".png"))
    source=ROOT/"data"/(name+".json")
    if source.exists():
        rows=read(source)
        for family in list(FAMILIES)[:2]:
            row=next((r for r in rows if r["family"]==family and r["experiment"].startswith("lhs") and r["geometry_path"]),None)
            if row:
                from pathlib import Path
                g=read(Path(row["geometry_path"]).parent/"geometry.json")
                geometry_views(read(ROOT/"artifacts/baselines_v2"/family/"geometry.json"),folder/(family+"_overlay.png"),g)
    for kind in ("design","schedule"):
        source=ROOT/"artifacts/software_smoke"/(kind+".json")
        if source.exists():
            result=read(source)
            plot_learning(result,folder/(kind+"_learning.png"))
            if kind=="schedule":
                plot_scheduling(result["records"][0],folder/"fuel_schedule.png")
    physical_diagnostics(folder,name)

def physical_diagnostics(folder,name):
    source=ROOT/'data/mesh_check.json'
    if source.exists():
        data=read(source)
        fig,axes=plt.subplots(1,3,figsize=(10,3.5),layout='constrained')
        for ax,key,label in zip(axes,('cl','cmy','cdiw'),('CL','CMy','CDi')):
            ax.plot(range(len(data['points'])),[p[key] for p in data['points']],marker='o')
            ax.set_xticks(range(len(data['points'])),['x'.join(map(str,p['mesh'])) for p in data['points']])
            ax.set(xlabel='Native mesh settings',ylabel=label)
        fig.suptitle('Direct VSPAERO mesh diagnostic · alpha 2°, tail 0° · untrimmed')
        fig.savefig(folder/'mesh_refinement.png',dpi=145)
        plt.close(fig)
    refpath=ROOT/'data/reference.json'
    if refpath.exists():
        ref=read(refpath)
        result=read(ref['result_path'])
        loading=result['sections']['coupled']['loading']
        fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained')
        ax.barh(['Required loaded fuel','Estimated usable capacity'],[loading['required_kg'],loading['capacity_kg']],color=['#D87231','#28799C'])
        ax.set(xlabel='Fuel [kg]',title='Archived MkII A-000 reference · estimated fuel capacity fails')
        fig.savefig(folder/'reference_capacity.png',dpi=145)
        plt.close(fig)
    source=ROOT/'data'/(name+'.json')
    if source.exists():
        rows=read(source)
        fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        for f in FAMILIES:
            r=[x for x in rows if x['family']==f and x['span_m'] is not None]
            ax.scatter([x['span_m'] for x in r],[x['sref_m2'] for x in r],s=14,label=f)
        ax.set(xlabel='Nominal reference span [m]',ylabel='Reference area [m²]',title='Geometry design space · ring area uses circumference × chord')
        ax.legend(fontsize=8)
        fig.savefig(folder/'design_space.png',dpi=145)
        plt.close(fig)
