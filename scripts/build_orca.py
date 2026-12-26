"""Turn the orca model into the small files the ocean uses. Needs numpy and Pillow.

Model: "ORCA" by Cenker Turhan, CC BY 4.0, https://sketchfab.com/3d-models/orca-db32f6164828462eaf8d3fe87c0aad85
Run: python scripts/build_orca.py <model.glb>
"""
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "frontend/public/ocean"
raw = Path(sys.argv[1]).read_bytes()
n = struct.unpack("<I", raw[12:16])[0]
G, start = json.loads(raw[20 : 20 + n]), 28 + n


def view(i, a=0, size=None):
    v = G["bufferViews"][i]
    o = start + v.get("byteOffset", 0) + a
    return raw[o : o + (size or v["byteLength"])], v.get("byteStride")


def read(i):
    a = G["accessors"][i]
    t, k = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]], {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    b, stride = view(a["bufferView"], a.get("byteOffset", 0), None)
    w = np.dtype(t).itemsize * k
    return np.array([np.frombuffer(b, t, k, j * (stride or w)) for j in range(a["count"])])


p = G["meshes"][0]["primitives"][0]
pos, nor, uv = (read(p["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
idx = read(p["indices"])
# Nose at +x, seven metres long.
k = 7 / np.ptp(pos[:, 2])
P = np.stack([(pos[:, 2] - pos[:, 2].max()) * k + 3.5, pos[:, 1] * k, -pos[:, 0] * k], 1)
N = np.stack([nor[:, 2], nor[:, 1], -nor[:, 0]], 1)
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
# How far along a flipper each point is: 0 on the body, 1 at the tip.
side = np.where(P[:, 2] < 0, -1, 1)
m = P * np.stack([np.ones(len(P)), np.ones(len(P)), side], 1)
near = (m[:, 0] > 0.6) & (m[:, 0] < 2.6) & (m[:, 1] < -0.3)
root = np.array([1.80, -0.57, 0.53])
tip = m[near][m[near][:, 1].argmin()]
d = tip - root
f = np.where(near, ((m - root) @ d) / (d @ d), 0).clip(0, 1)
f = np.where(m[:, 2] < 0.40, 0, f)
print("points", len(P), "triangles", len(idx) // 3, "flipper tip", tip.round(2), "points on flippers", int((f > 0.05).sum()))
with open(OUT / "orca.bin", "wb") as h:
    h.write(struct.pack("<II", len(P), len(idx)))
    h.write(np.round(P / 4 * 32767).astype("<i2").tobytes())
    h.write(np.round(uv.clip(0, 1) * 65535).astype("<u2").tobytes())
    h.write(idx.astype("<u2").tobytes())
    h.write(np.round(N * 127).astype("i1").tobytes())
    h.write(np.round(f * 255).astype("u1").tobytes())
mat = G["materials"][p["material"]]
for name, t, q in (("color", mat["pbrMetallicRoughness"]["baseColorTexture"], 88), ("normal", mat["normalTexture"], 84)):
    im = Image.open(io.BytesIO(view(G["images"][G["textures"][t["index"]]["source"]]["bufferView"])[0])).convert("RGB")
    im.save(OUT / f"orca-{name}.webp", quality=q, method=6)
for x in sorted(OUT.glob("orca*")):
    print(x.name, x.stat().st_size // 1000, "KB")
