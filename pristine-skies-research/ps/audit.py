"""Topology diagnostics of exported surfaces, without claiming a structural union."""
from collections import Counter
import numpy as np
from .geometry import triangles
from .core import save

def mesh_audit(model, output=None, tolerance_m=1e-6):
    tri=triangles(model['stl'])
    points=np.rint(tri.reshape(-1,3)/tolerance_m).astype(np.int64)
    vertices,index=np.unique(points,axis=0,return_inverse=True)
    faces=index.reshape(-1,3)
    parent=list(range(len(vertices)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    edges=Counter()
    degenerate=0
    seen=set()
    duplicates=0
    for face in faces:
        a,b,c=map(int,face)
        if len({a,b,c})<3:
            degenerate+=1
            continue
        key=tuple(sorted((a,b,c)))
        duplicates+=key in seen
        seen.add(key)
        for i,j in ((a,b),(b,c),(c,a)):
            edges[tuple(sorted((i,j)))]+=1
            parent[root(i)]=root(j)
    result={
        'model_sha256':model['model_sha256'],'weld_tolerance_m':tolerance_m,
        'triangle_count':len(faces),'welded_vertex_count':len(vertices),
        'degenerate_faces':degenerate,'duplicate_faces':duplicates,
        'boundary_edges':sum(n==1 for n in edges.values()),
        'nonmanifold_edges':sum(n>2 for n in edges.values()),
        'connected_vertex_components':len({root(i) for i in range(len(vertices))}),
        'native_projected_span_m':model['native_bounds_m'][1][1]-model['native_bounds_m'][0][1],
        'structural_connectivity_verified':False,'intersection_check':'Unresolved',
        'scope':'Welded raw STL topology only. Intersecting components are not a conformal union. Connectivity of overlapping solids and aerodynamic panel suitability are separate unresolved checks.'}
    if output:
        save(output,result)
    return result
