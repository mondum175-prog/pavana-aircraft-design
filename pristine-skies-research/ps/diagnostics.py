"""Numerical diagnostic at fixed controls. Never supplies a trimmed mission polar."""
import time
from .core import ROOT,read,save
from .geometry import build
from .evaluation import native_point,BudgetExhausted

def mesh_check(mission,budget):
    folder=ROOT/'artifacts/mesh_check'/str(time.time_ns())
    geometry=build('PS-RL-B00',{},folder/'geometry')
    points=[]
    reason=None
    for mesh in ((7,17),(13,33),(19,49)):
        try:
            points.append(native_point(geometry,mission,2.,0.,folder/f'{mesh[0]}-{mesh[1]}',budget,mesh))
        except BudgetExhausted as exc:
            reason=str(exc)
            break
    all_accepted=len(points)==3 and all(p['history_accepted'] for p in points)
    deltas=[]
    if all_accepted:
        for a,b in zip(points,points[1:]):
            deltas.append({**{k:abs(b[k]-a[k]) for k in ('cl','cmy','cdiw')},
                           'relative_induced_drag':abs(b['cdiw']-a['cdiw'])/abs(b['cdiw'])})
    drag_screen=all_accepted and all(d['relative_induced_drag']<=.01 for d in deltas)
    result={'method':'Fixed alpha 2 deg, tail incidence 0 deg, same configuration on three independent native meshes',
            'points':points,'successive_absolute_deltas':deltas,'all_histories_accepted':all_accepted,
            'provisional_drag_change_limit':.01,'provisional_drag_refinement_pass':drag_screen,
            'trimmed':False,'physical_validation':False,'mission_eligible':False,
            'blocker':reason or ('Drag refinement exceeds the provisional 1% screen' if all_accepted and not drag_screen else 'A trimmed polar and independent physical validation are still required' if all_accepted else 'One or more mesh histories did not pass numerical screening')}
    save(folder/'result.json',result)
    save(ROOT/'data/mesh_check.json',{'path':str(folder/'result.json'),**result})
    return result
