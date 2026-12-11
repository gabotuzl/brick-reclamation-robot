"""
Make good and damaged bricks for MuJoCo. Run it once:

    python make_bricks.py

Writes a "bricks" folder inside assets:
    assets/bricks/index.json             every brick: name, damaged, defect type
    assets/bricks/<name>/full.obj        whole brick, for collision
    assets/bricks/<name>/body.obj        original brick surface, for looks
    assets/bricks/<name>/defect.obj      damaged surface, for looks (damaged bricks only)

Damaged bricks are split evenly between: broken_end, chip, spall, crack.

Needs: pip install numpy trimesh manifold3d
"""

import json
from pathlib import Path

import numpy as np
import trimesh

N_GOOD = 200
N_DAMAGED = 200
SEED = 0
OUT_DIR = Path(__file__).resolve().parent / "bricks"
SIZE = np.array([0.190, 0.090, 0.050])  # metres: length, width, height


def blob(rng, radii, center, rough, jag=0.0, detail=4):
    """A lumpy ball: a sphere with random bumps, stretched to `radii`."""
    s = trimesh.creation.icosphere(subdivisions=detail)
    v = s.vertices
    bumps = 1 + rough * np.sin(v @ rng.normal(size=(3, 8)) * 3 + rng.uniform(0, 6.3, 8)).mean(1)
    bumps += jag * rng.normal(size=len(v))
    s.vertices = v * bumps[:, None] * radii + center
    return s


# Each defect returns the shapes to cut out of the brick.
def broken_end(rng, half):
    """A big lumpy ball takes a chunk (10-50% of the length) off one end."""
    side = rng.choice([-1, 1])
    break_x = side * half[0] * (1 - 2 * rng.uniform(0.10, 0.50))
    R = 0.15
    center = [break_x + side * R, rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01)]
    return [blob(rng, R, center, rough=0.04, jag=0.015, detail=5)]


def chip(rng, half):
    """A flake off a corner or an edge: a big ball that only grazes the brick,
    so the broken surface is nearly flat."""
    size = rng.uniform(0.005, 0.030)
    R = 0.12
    signs = rng.choice([-1, 1], 3)
    point = half * signs                          # a corner
    out = signs * rng.uniform(0.7, 1.4, 3)        # direction pointing away from the brick
    radii = np.full(3, R)
    if rng.random() < 0.5:                        # or somewhere along an edge
        axis = rng.integers(3)
        length = min(3 * size, 1.6 * half[axis])
        point[axis] = rng.uniform(-half[axis] + length / 2, half[axis] - length / 2)
        out[axis] = 0
        radii[axis] = length / 2 * np.sqrt(R / size)   # keeps the chip `length` long
    out /= np.linalg.norm(out)
    return [blob(rng, radii, point + out * (R - size / 2), rough=0.02, jag=0.004, detail=6)]


def spall(rng, half):
    """A shallow, ragged dent in one face."""
    axis, sign = rng.integers(3), rng.choice([-1, 1])
    depth = rng.uniform(0.001, 0.006)
    point = rng.uniform(-0.6 * half, 0.6 * half)
    point[axis] = sign * half[axis]
    radii = np.minimum(rng.uniform(0.007, 0.025) * rng.uniform(0.6, 1.4, 3), 0.5 * half)
    radii[axis] = 2 * depth
    point[axis] += sign * 0.8 * depth             # mostly outside, so it bites ~depth deep
    return [blob(rng, radii, point, rough=0.35, jag=0.03)]


def crack(rng, half):
    """A thin groove wandering across one face, made of short straight pieces."""
    axis, sign = rng.integers(3), rng.choice([-1, 1])
    u, v = [k for k in range(3) if k != axis]
    normal = np.zeros(3)
    normal[axis] = sign
    width, depth = rng.uniform(0.0008, 0.002), rng.uniform(0.001, 0.0035)
    p = rng.uniform(-0.8 * half, 0.8 * half)
    p[axis] = sign * half[axis]
    angle = rng.uniform(0, 2 * np.pi)
    pieces = []
    for _ in range(rng.integers(4, 10)):
        angle += rng.normal(0, 0.4)
        q = p.copy()
        q[u] += np.cos(angle) * rng.uniform(0.006, 0.012)
        q[v] += np.sin(angle) * rng.uniform(0.006, 0.012)
        q = np.clip(q, -half, half)
        length = np.linalg.norm(q - p)
        if length < 1e-4:
            break
        x = (q - p) / length
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(normal, x), normal, (p + q) / 2
        pieces.append(trimesh.creation.box((length + width, width, 2 * depth), transform=T))
        p = q
    return pieces


DEFECTS = {"broken_end": broken_end, "chip": chip, "spall": spall, "crack": crack}


def damaged_faces(mesh, half):
    """True for every triangle that is NOT lying flat on one of the box's six faces."""
    c, n = mesh.triangles_center, mesh.face_normals
    on_box = np.zeros(len(c), bool)
    for a in range(3):
        on_box |= (np.abs(np.abs(c[:, a]) - half[a]) < 1e-5) & (np.abs(n[:, a]) > 0.99)
    return ~on_box


def main():
    index = []
    for i in range(N_GOOD + N_DAMAGED):
        rng = np.random.default_rng([SEED, i])     # same seed -> same bricks every run
        is_damaged = i >= N_GOOD
        name = f"damaged_{i - N_GOOD:04d}" if is_damaged else f"good_{i:04d}"
        defect = list(DEFECTS)[i % 4] if is_damaged else None

        dims = SIZE + rng.uniform(-0.0015, 0.0015, 3)   # small size variation
        half = dims / 2
        brick = trimesh.creation.box(dims)
        if is_damaged:
            for _ in range(10):                     # retry if a cut goes wrong (rare)
                cut = trimesh.boolean.difference([brick] + DEFECTS[defect](rng, half), engine="manifold")
                if cut.is_watertight and cut.body_count == 1 and damaged_faces(cut, half).any():
                    break
            brick = cut

        folder = OUT_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        hit = damaged_faces(brick, half)
        brick.export(folder / "full.obj", digits=10)
        brick.submesh([np.flatnonzero(~hit)], append=True).export(folder / "body.obj", digits=10)
        if hit.any():
            brick.submesh([np.flatnonzero(hit)], append=True).export(folder / "defect.obj", digits=10)

        index.append({"name": name, "damaged": is_damaged, "defect": defect})
        print(f"[{i + 1}/{N_GOOD + N_DAMAGED}] {name} {defect or ''}")

    (OUT_DIR / "index.json").write_text(json.dumps(index, indent=1))
    print(f"Done: {len(index)} bricks in {OUT_DIR}")


if __name__ == "__main__":
    main()