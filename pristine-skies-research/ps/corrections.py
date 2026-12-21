"""Derive corrected wetted areas without changing original pilot evidence."""
import csv
import time
from pathlib import Path
from .core import ROOT,read,save,digest,execute_script,FOOTER,code_hash

def correct_dataset(name):
    source=ROOT/'data'/(name+'.json')
    rows=read(source)
    folder=ROOT/'artifacts/wetted_area_correction'/name
    corrected=[]
    for row in rows:
        row=dict(row)
        path=Path(row['geometry_path']) if row['geometry_path'] else None
        job=folder/row['evaluation_id'][:20]
        output=job/'correction.json'
        correction=None
        if path and path.exists():
            if output.exists():
                correction=read(output)
                if correction['model_sha256']!=digest(path):
                    raise ValueError('Source geometry changed')
                if digest(job/'comp_geom.csv')!=correction['csv_sha256']:
                    raise ValueError('Corrected CompGeom evidence changed')
            else:
                if digest(path)!=row['geometry_sha256']:
                    raise ValueError('Source geometry checksum mismatch')
                script=(f'void main(){{ReadVSPFile("{path.as_posix()}");Update();'
                        f'SetComputationFileName(COMP_GEOM_CSV_TYPE,"{(job/"comp_geom.csv").as_posix()}");'
                        'ComputeCompGeom(SET_ALL,false,COMP_GEOM_CSV_TYPE);'+FOOTER)
                execution,_=execute_script(script,job,30)
                if execution['status']!='completed':
                    raise ValueError('CompGeom correction failed: '+str(job))
                with (job/'comp_geom.csv').open() as handle:
                    values=list(csv.reader(handle))
                if any(r and r[0]=='MeshGeom' for r in values):
                    raise ValueError('Unexpected mesh included in source CAD')
                total=next(float(r[2]) for r in values if r and r[0]=='Totals')
                correction={'source_evaluation_id':row['evaluation_id'],'model_sha256':digest(path),
                            'code_revision':code_hash(),'wetted_area_m2':total,'csv_sha256':digest(job/'comp_geom.csv'),
                            'method':'CompGeom applied once to the saved pure parametric CAD before any mesh export',
                            'execution':execution}
                save(output,correction)
        row['original_wetted_area_m2']=row['wetted_area_m2']
        row['wetted_area_m2']=correction['wetted_area_m2'] if correction else None
        row['area_correction_path']=str(output) if correction else None
        if path:
            model=read(path.parent/'geometry.json')
            row['native_span_m']=model['native_bounds_m'][1][1]-model['native_bounds_m'][0][1]
            original=read(row['result_path'])
            row['span_screen_pass']=row['native_span_m']<=original['inputs']['mission']['span_limit_m']+1e-6
        corrected.append(row)
    destination=ROOT/'data'/(name+'_corrected.json')
    save(destination,corrected)
    with destination.with_suffix('.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(corrected[0]))
        writer.writeheader()
        writer.writerows(corrected)
    save(folder/'manifest.json',{'source':str(source),'source_sha256':digest(source),'derived':str(destination),
                               'derived_sha256':digest(destination),'count':len(corrected),
                               'scope':'Only wetted-area metadata corrected. All aerodynamic and feasibility results unchanged.'})
    return destination
