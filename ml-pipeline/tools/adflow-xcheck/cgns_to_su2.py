"""Convert a one-cell-wide pyHyp O-mesh (single CGNS block, i around the airfoil, k away from it) to a 2D SU2 mesh.

Usage (inside the ADflow environment): python cgns_to_su2.py mesh.cgns out.su2
Every node and cell is kept, so SU2 and ADflow see the same grid. Markers: AIRFOIL and FARFIELD.
"""
import sys

import numpy as np
from cgnsutilities.cgnsutilities import readGrid

grid = readGrid(sys.argv[1])
assert len(grid.blocks) == 1, "expected one block"
xyz = grid.blocks[0].coords
assert xyz.shape[1] == 2, "expected one cell across the span"
# the two span planes agree to round-off: exactly at the wall, about 2e-8 chord at the 100-chord farfield
gap = np.abs(xyz[:, 0, :, :2] - xyz[:, 1, :, :2]).max(-1)
radius = np.hypot(xyz[:, 0, :, 0], xyz[:, 0, :, 1])
if "--average" in sys.argv:
    # IDWarp's fast mode moves the two planes slightly differently away from the wall: use their mean
    assert gap.min(0).min() < 1e-12 and (gap <= 1e-2 * (1 + radius)).all(), "span planes differ too much"
    print("largest span-plane difference", gap.max(), "averaged")
    p = xyz[..., :2].mean(1)
else:
    assert (gap <= 1e-9 * (1 + radius)).all(), "span planes differ"
    p = xyz[:, 0, :, :2]
assert np.abs(p[0] - p[-1]).max() < 1e-12, "block is not a closed O-mesh"
if np.hypot(*np.ptp(p[:, 0], axis=0)) > np.hypot(*np.ptp(p[:, -1], axis=0)):
    p = p[:, ::-1]  # wall first
p = p[:-1]
ni, nk = p.shape[:2]
node = np.arange(ni * nk).reshape(ni, nk)
nxt = np.roll(node, -1, axis=0)
quads = np.stack([node[:, :-1], nxt[:, :-1], nxt[:, 1:], node[:, 1:]], -1).reshape(-1, 4)
q = p.reshape(-1, 2)[quads]
d1, d2 = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
if np.median(area) < 0:
    quads, area = quads[:, ::-1], -area
assert area.min() > 0, f"{(area <= 0).sum()} cells with non-positive area"
with open(sys.argv[2], "w") as out:
    out.write(f"NDIME= 2\nNELEM= {len(quads)}\n")
    out.writelines(f"9 {a} {b} {c} {d}\n" for a, b, c, d in quads)
    out.write(f"NPOIN= {ni * nk}\n")
    out.writelines(f"{x:.16e} {y:.16e}\n" for x, y in p.reshape(-1, 2))
    out.write("NMARK= 2\n")
    for name, k in (("AIRFOIL", 0), ("FARFIELD", nk - 1)):
        out.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {ni}\n")
        out.writelines(f"3 {a} {b}\n" for a, b in zip(node[:, k], nxt[:, k]))
print(len(quads), "cells", ni * nk, "nodes", "wall x", p[:, 0, 0].min(), p[:, 0, 0].max(), "farfield radius", np.abs(p[:, -1]).max())