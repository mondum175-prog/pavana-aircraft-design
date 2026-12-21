"""Procedural render of an aircraft hangar at night, used as the page background.
Analytic ray tracing in numpy: barrel-vault roof, glossy floor, open doors, airliner silhouette.
Output: assets/hangar.webp (generated for this project; no third-party imagery)."""
import numpy as np, sys
from PIL import Image, ImageFilter, ImageDraw

W, H = int(sys.argv[1]) if len(sys.argv) > 1 else 2400, 0
H = W * 9 // 16
rng = np.random.default_rng(7)

CAM = np.array([0.0, 2.2, 0.0])
pitch = np.radians(7.0)
fov = np.radians(78)
j, i = np.mgrid[0:H, 0:W].astype(np.float32)
u = (i + 0.5) / W * 2 - 1
v = 1 - (j + 0.5) / H * 2
tanf = np.tan(fov / 2)
dx = u * tanf; dy = v * tanf * H / W; dz = np.ones_like(u)
# pitch up
cy, sy = np.cos(pitch), np.sin(pitch)
dy2 = dy * cy + dz * sy; dz2 = -dy * sy + dz * cy
D = np.stack([dx, dy2, dz2], -1); D /= np.linalg.norm(D, axis=-1, keepdims=True)

YC, R = -12.0, 38.0         # vault circle centre (0,YC) radius R
BACK = 100.0                # back wall z
DOOR_W, DOOR_H = 30.0, 17.0
lights = []
for k in range(8):
    z = 8 + k * 12
    for th in (-0.42, 0.0, 0.42):
        r = R - 3.5
        lights.append((r * np.sin(th), YC + r * np.cos(th), z))
lights = np.array(lights)

def sky(Dv, P):
    """colour of open door: night sky."""
    y = np.clip(P[..., 1] / DOOR_H, 0, 1)
    c0 = np.array([0.75, 0.32, 1.1]); c1 = np.array([0.03, 0.03, 0.14])
    col = c0 * (1 - y[..., None]) ** 2.2 + c1 * (1 - (1 - y[..., None]) ** 2.2)
    col *= 0.9
    # horizon glow + runway lights
    hz = np.exp(-((P[..., 1] - 0.6) / 0.5) ** 2)[..., None] * np.array([0.9, 0.5, 1.0]) * 0.6
    return col + hz

def shade_surface(P, N, base):
    """diffuse lighting from hanging lights."""
    acc = np.zeros(P.shape[:-1] + (3,), np.float32)
    for L in lights:
        Lv = L - P; d2 = (Lv ** 2).sum(-1); d = np.sqrt(d2)
        ndl = np.clip((N * Lv).sum(-1) / d, 0, 1)
        acc += (ndl * 14.0 / (d2 + 4.0))[..., None] * np.array([1.0, 0.92, 1.0])
    return base * (0.015 + acc)

def trace(O, Dv, depth=0):
    """returns colour for rays O + t Dv (no floor if depth>0 handled by caller)."""
    shp = Dv.shape[:-1]
    col = np.zeros(shp + (3,), np.float32)
    # vault: (x)^2 + (y-YC)^2 = R^2, take far root
    ox, oy = O[..., 0], O[..., 1] - YC
    a = Dv[..., 0] ** 2 + Dv[..., 1] ** 2
    b = 2 * (ox * Dv[..., 0] + oy * Dv[..., 1])
    c = ox ** 2 + oy ** 2 - R * R
    disc = np.maximum(b * b - 4 * a * c, 0)
    tv = (-b + np.sqrt(disc)) / (2 * a + 1e-9)
    tb = (BACK - O[..., 2]) / np.where(np.abs(Dv[..., 2]) < 1e-6, 1e-6, Dv[..., 2])
    tb = np.where(tb > 0, tb, np.inf)
    t = np.minimum(tv, tb)
    P = O + Dv * t[..., None]
    hit_back = tb < tv
    # vault shading
    th = np.arctan2(P[..., 0], P[..., 1] - YC)
    N = -np.stack([P[..., 0], P[..., 1] - YC, np.zeros(shp)], -1) / R
    fz = np.abs(((P[..., 2] / 12.0) % 1.0) - 0.5)
    rib = np.clip(1 - np.abs(fz - 0.5) / 0.035, 0, 1)
    rib2 = np.clip(1 - np.abs(((P[..., 2] / 6.0) % 1.0) - 0.0) / 0.02, 0, 1) * 0.4
    purl = np.clip(1 - np.abs(((th / 0.07) % 1.0) - 0.5) / 0.06, 0, 1) * 0.5 * 0  # placeholder
    pl = np.abs(((th / 0.07) % 1.0) - 0.5)
    purl = np.clip(1 - np.abs(pl - 0.5) / 0.05, 0, 1) * 0.55
    # diagonal truss lacing between ribs
    lz = (P[..., 2] % 12.0) / 12.0
    lt = (th % 0.14) / 0.14
    lace = np.clip(1 - np.abs(lz - lt) / 0.03, 0, 1) * 0.35 + np.clip(1 - np.abs(lz - (1 - lt)) / 0.03, 0, 1) * 0.35
    base = np.array([0.16, 0.15, 0.24]) + (np.maximum(rib, rib2) * 0.55 + purl * 0.25 + lace * 0.25)[..., None] * np.array([0.55, 0.52, 0.7])
    vcol = shade_surface(P, N, base)
    # back wall with door
    in_door = (np.abs(P[..., 0]) < DOOR_W) & (P[..., 1] < DOOR_H) & (P[..., 1] > 0)
    wall_base = np.array([0.12, 0.11, 0.18]) * (1 + 0.25 * (np.abs(((P[..., 1] / 1.2) % 1) - 0.5) < 0.03))[..., None]
    wcol = shade_surface(P, np.broadcast_to(np.array([0, 0, -1.0]), P.shape), wall_base)
    frame = (np.abs(np.abs(P[..., 0]) - DOOR_W) < 0.5) & (P[..., 1] < DOOR_H + 0.5) | ((np.abs(P[..., 1] - DOOR_H) < 0.5) & (np.abs(P[..., 0]) < DOOR_W + 0.5))
    wcol = np.where(frame[..., None], np.array([0.5, 0.45, 0.65]) * 0.6, wcol)
    wcol = np.where(in_door[..., None], sky(Dv, P), wcol)
    col = np.where(hit_back[..., None], wcol, vcol)
    return col, P

# primary rays
O = np.broadcast_to(CAM, D.shape).astype(np.float32)
img, P = trace(O, D)
# floor
tf = np.where(D[..., 1] < -1e-4, -CAM[1] / D[..., 1], np.inf)
# compare with vault/back distance
tprim = np.linalg.norm(P - CAM, axis=-1)
floor = tf < tprim
PF = CAM + D * np.where(floor, tf, 0)[..., None]
Dr = D * np.array([1, -1, 1])
rcol, _ = trace(PF, Dr)
fN = np.broadcast_to(np.array([0, 1.0, 0]), PF.shape)
fx, fzz = PF[..., 0], PF[..., 2]
fbase = np.array([0.10, 0.10, 0.15]) * (1 + 0.08 * rng.standard_normal(PF.shape[:-1]))[..., None]
# floor markings
centre = (np.abs(fx) < 0.12) & (((fzz / 3.0) % 1.0) < 0.6)
lane = (np.abs(np.abs(fx) - 14) < 0.12)
bay = (np.abs(((fzz / 30.0) % 1.0) - 0.0) < 0.004 * 30 / 30) & (np.abs(fx) < 14)
mark = (centre | lane | bay)
fbase = np.where(mark[..., None], np.array([0.75, 0.6, 1.0]) * 0.55, fbase)
# expansion joints
joint = (np.abs(((fx / 6.0) % 1.0) - 0.5) > 0.497) | (np.abs(((fzz / 6.0) % 1.0) - 0.5) > 0.497)
fbase = np.where(joint[..., None], fbase * 0.6, fbase)
fcol = shade_surface(PF, fN, fbase) * 3.0
spill = np.exp(-np.maximum(BACK - fzz, 0) / 28.0) * np.exp(-(fx / 34.0) ** 2)
fcol = fcol + (spill * 0.35)[..., None] * np.array([0.55, 0.25, 0.9]) * (0.6 + 0.4 * fbase / 0.1)
cosi = np.abs(D[..., 1])
fres = 0.04 + 0.4 * (1 - cosi) ** 5
fcol = fcol * (1 - fres[..., None]) + rcol * fres[..., None]
img = np.where(floor[..., None], fcol, img)
fog_d = np.where(floor, tf, tprim)
fog = 1 - np.exp(-fog_d / 260.0)
img = img * (1 - fog[..., None]) + np.array([0.08, 0.06, 0.16]) * fog[..., None]

# light fixtures + glare (direct + mirrored in floor)
def glare(Dv, lights, strength, size):
    acc = np.zeros(Dv.shape[:-1] + (3,), np.float32)
    for L in lights:
        Lv = L - CAM; Ld = Lv / np.linalg.norm(Lv)
        cosang = (Dv * Ld).sum(-1)
        ang2 = 2 * (1 - cosang)
        dist = np.linalg.norm(Lv)
        s = size / dist
        acc += (np.exp(-ang2 / (s * s)) * 3.0 + np.exp(-ang2 / (s * s * 40)) * 0.25)[..., None] * strength
    return acc
img += glare(D, lights, np.array([1.0, 0.93, 1.0]), 0.55)
mir = lights * np.array([1, -1, 1]) + np.array([0, 0, 0])
img += glare(D, mir, np.array([0.7, 0.6, 0.9]) * 0.35, 0.9) * floor[..., None]

img = np.clip(img, 0, None)
img = img / (1 + img)  # tone map
img = np.power(img, 1 / 2.2)
im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))

# airliner silhouette (front view) parked in front of the doors
def proj(p):
    p = np.array(p, float) - CAM
    y = p[1] * cy - p[2] * sy; z = p[1] * sy + p[2] * cy
    return ((p[0] / z / tanf + 1) / 2 * W, (1 - y / z / (tanf * H / W)) / 2 * H)
sil = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(sil)
Z = 62.0
def poly(pts):
    dr.polygon([proj((x, y, Z)) for x, y in pts], fill=255)
def circ(xc, yc, r, n=64):
    poly([(xc + r * np.cos(a), yc + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, n)])
fy = 4.6
circ(0, fy, 2.0)                                   # fuselage
poly([(-1.8, fy - 0.9), (-17.5, fy + 0.4), (-17.5, fy + 0.7), (-1.8, fy - 0.3)])  # wings (dihedral)
poly([(1.8, fy - 0.9), (17.5, fy + 0.4), (17.5, fy + 0.7), (1.8, fy - 0.3)])
for s in (-1, 1):
    circ(s * 5.8, fy - 1.6, 1.05)                  # engines
    poly([(s * 5.6, fy - 0.6), (s * 6.0, fy - 0.6), (s * 6.0, fy - 0.9), (s * 5.6, fy - 0.9)])
    poly([(s * 0.3, fy + 1.5), (s * 6.3, fy + 2.4), (s * 6.3, fy + 2.6), (s * 0.3, fy + 1.9)])  # stabiliser
    poly([(s * 0.35, 0.0), (s * 0.55, 0.0), (s * 0.55, fy - 1.5), (s * 0.35, fy - 1.5)])     # nose gear
    poly([(s * 2.6, 0.0), (s * 3.1, 0.0), (s * 2.9, fy - 1.6), (s * 2.4, fy - 1.6)])         # mains
poly([(-0.18, fy + 1.6), (0.18, fy + 1.6), (0.12, fy + 9.2), (-0.12, fy + 9.2)])          # fin
silA = np.asarray(sil.filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255
# floor reflection of silhouette
refl = Image.new("L", (W, H), 0); rd = ImageDraw.Draw(refl)
arr = np.asarray(im, np.float32) / 255
body = np.array([0.03, 0.025, 0.06])
rim = np.asarray(sil.filter(ImageFilter.GaussianBlur(5)), np.float32) / 255
rim = np.clip(rim - silA, 0, 1)[..., None] * np.array([0.6, 0.45, 0.95]) * 0.9
arr = arr * (1 - silA[..., None]) + body * silA[..., None] + rim * 0.6
# mirror silhouette for the floor reflection: rebuild with y -> -y
sil2 = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(sil2)
_poly = poly
def poly(pts):
    dr.polygon([proj((x, -y, Z)) for x, y in pts], fill=255)
circ(0, fy, 2.0)
poly([(-1.8, fy - 0.9), (-17.5, fy + 0.4), (-17.5, fy + 0.7), (-1.8, fy - 0.3)])
poly([(1.8, fy - 0.9), (17.5, fy + 0.4), (17.5, fy + 0.7), (1.8, fy - 0.3)])
for s in (-1, 1):
    circ(s * 5.8, fy - 1.6, 1.05)
    poly([(s * 0.35, 0.0), (s * 0.55, 0.0), (s * 0.55, fy - 1.5), (s * 0.35, fy - 1.5)])
    poly([(s * 2.6, 0.0), (s * 3.1, 0.0), (s * 2.9, fy - 1.6), (s * 2.4, fy - 1.6)])
mA = np.asarray(sil2.filter(ImageFilter.GaussianBlur(4)), np.float32) / 255 * 0.55
arr = arr * (1 - mA[..., None]) + body * mA[..., None]
im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))

# bloom
a = np.asarray(im, np.float32) / 255
bright = np.clip(a - 0.45, 0, 1)
bl = np.asarray(Image.fromarray((bright * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(W / 90)), np.float32) / 255
a = np.clip(a + bl * 1.1 * np.array([0.95, 0.85, 1.0]), 0, 1)
# vignette
r2 = (u ** 2 + v ** 2)
a *= (1 - 0.35 * r2 ** 1.2)[..., None].clip(0, 1)
a += rng.normal(0, 0.008, a.shape)  # film grain to avoid banding
im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
im.save(sys.argv[2] if len(sys.argv) > 2 else "hangar.webp", quality=82, method=6)
print("ok", im.size)
