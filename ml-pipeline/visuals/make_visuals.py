"""Make visual aids: aircraft renders (PNG) from the OpenVSP STL export and airfoil overlays (SVG).

No plotting libraries needed: a small point-splat renderer with a depth buffer and a
minimal PNG writer. Run from the repository root:
    python -B visuals/make_visuals.py
"""
import re
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def read_stl(path):
    text = Path(path).read_text(errors="replace")
    numbers = np.array(re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text), dtype=float)
    return numbers.reshape(-1, 3, 3)


def write_png(path, image):
    h, w, _ = image.shape
    raw = b"".join(b"\x00" + image[y].tobytes() for y in range(h))
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def render(triangles, path, *, azimuth, elevation, width=2000, height=1200, base=(86, 132, 196),
           background=(255, 255, 255), highlight=None):
    a, e = np.radians(azimuth), np.radians(elevation)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    rot = rx @ rz
    tri = triangles @ rot.T
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    normal = normal / np.maximum(area, 1e-12)[:, None]
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    scale = 0.92 * min(width / (hi[0] - lo[0]), height / (hi[2] - lo[2]))
    # sample enough points per triangle that splats overlap
    count = np.clip(np.ceil(area / 2 * scale * scale * 8).astype(int), 3, 200000)
    index = np.repeat(np.arange(len(tri)), count)
    rng = np.random.default_rng(1)
    u, v = rng.random(len(index)), rng.random(len(index))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    p = tri[index, 0] + u[:, None] * (tri[index, 1] - tri[index, 0]) + v[:, None] * (tri[index, 2] - tri[index, 0])
    x = ((p[:, 0] - (lo[0] + hi[0]) / 2) * scale + width / 2).astype(int)
    y = (height / 2 - (p[:, 2] - (lo[2] + hi[2]) / 2) * scale).astype(int)
    depth = -p[:, 1]  # camera looks along +y
    ok = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, depth, index = x[ok], y[ok], depth[ok], index[ok]
    pixel = y * width + x
    order = np.lexsort((depth, pixel))
    pixel, index = pixel[order], index[order]
    last = np.r_[pixel[1:] != pixel[:-1], True]  # nearest sample per pixel
    pixel, index = pixel[last], index[last]
    light = np.array([-0.35, -0.75, 0.55])
    light = light / np.linalg.norm(light)
    shade = 0.38 + 0.62 * np.abs(normal[index] @ light)
    color = np.tile(np.array(base, dtype=float), (len(index), 1))
    if highlight is not None:
        mask = highlight[index]
        color[mask] = (232, 120, 56)
    image = np.tile(np.array(background, dtype=np.uint8), (height * width, 1))
    image[pixel] = np.clip(color * shade[:, None], 0, 255).astype(np.uint8)
    write_png(path, image.reshape(height, width, 3))


def airfoil_svg(path, sections, title):
    colors = ["#8a8f98", "#2f6fbd", "#e07a2f", "#2a9d6f"]
    w, h, pad = 1200, 420, 50
    sx = (w - 2 * pad)
    y_scale = sx * 2.2  # exaggerate thickness so the shapes can be told apart
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
             f'<rect width="{w}" height="{h}" fill="white"/>',
             f'<text x="{pad}" y="34" font-size="22" fill="#1b1f24">{title}</text>',
             f'<line x1="{pad}" y1="{h/2+20}" x2="{w-pad}" y2="{h/2+20}" stroke="#d0d4da" stroke-dasharray="6 6"/>']
    for i, (name, (x, upper, lower)) in enumerate(sections.items()):
        pts = [(pad + xi * sx, h / 2 + 20 - yi * y_scale) for xi, yi in zip(x[::-1], upper[::-1])]
        pts += [(pad + xi * sx, h / 2 + 20 - yi * y_scale) for xi, yi in zip(x[1:], lower[1:])]
        d = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts) + " Z"
        parts.append(f'<path d="{d}" fill="none" stroke="{colors[i % 4]}" stroke-width="2.4"/>')
        parts.append(f'<rect x="{pad + 300 * i}" y="{h-34}" width="26" height="5" fill="{colors[i % 4]}"/>'
                     f'<text x="{pad + 300 * i + 34}" y="{h-26}" font-size="17" fill="#1b1f24">{name}</text>')
    parts.append(f'<text x="{w-pad}" y="34" font-size="14" fill="#6b7280" text-anchor="end">vertical scale x2.2</text></svg>')
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def main():
    triangles = read_stl(HERE / "cad/a71-full-aircraft.stl")
    render(triangles, HERE / "a71-aircraft-perspective.png", azimuth=-140, elevation=26)
    render(triangles, HERE / "a71-aircraft-top.png", azimuth=0, elevation=90, height=1500)
    render(triangles, HERE / "a71-aircraft-side.png", azimuth=0, elevation=0, height=700)
    render(triangles, HERE / "a71-aircraft-front.png", azimuth=-90, elevation=0, height=700)
    try:
        from pavana_ml import bridge
        from pavana_ml.run_trim_search import CAMBER_LIMITS
        _, study, _, geometry = bridge.codex()
        ctx = bridge.context()
        sec = lambda s: (np.asarray(study.X), np.asarray(s)[0], np.asarray(s)[1])
        lead = geometry.proposal(ctx["base"], np.array([0.129, -0.348, 0.888, 0.274]) * CAMBER_LIMITS)
        airfoil_svg(HERE / "airfoils-overlay.svg", {
            "Stock A-71 section": sec(ctx["base"]), "Published reference (SuperFoil 26246)": sec(bridge.reference_airfoil()),
            "PAVANA lead candidate": sec(lead)}, "Wing section at the kink station")
    except Exception as error:  # the renders above do not need the solver bridge
        print("airfoil overlay skipped:", error)


if __name__ == "__main__":
    main()
