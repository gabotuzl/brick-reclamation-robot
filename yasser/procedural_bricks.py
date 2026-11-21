import os
import mujoco
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROC_MESH_DIR = PROJECT_ROOT / "data" / "procedural_meshes"


def _write_obj(filepath, vertices, faces):
    """Writes a watertight triangulated mesh to an .obj file for MuJoCo."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        f.write("# Procedural Brick Mesh\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            # OBJ indices are 1-based
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def generate_procedural_brick_mesh(filepath, defect_type="good", rng=None):
    """
    Generates a unique 3D brick mesh in Python (nominal 190 x 90 x 50 mm)
    and returns exact ground-truth metadata including the 3D defect normal
    so camera images can be automatically labeled with `visible_defect=True/False`.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Standard nominal half-extents (L/2 = 0.095, W/2 = 0.045, H/2 = 0.025)
    hx = 0.095 + rng.uniform(-0.001, 0.001)
    hy = 0.045 + rng.uniform(-0.001, 0.001)
    hz = 0.025 + rng.uniform(-0.0005, 0.0005)

    # 8 standard box vertices:
    # 0:(-,-,-), 1:(+,-,-), 2:(+,+,-), 3:(-,+,-)  [Bottom z = -hz]
    # 4:(-,-,+), 5:(+,-,+), 6:(+,+,+), 7:(-,+,+)  [Top    z = +hz]
    verts = np.array([
        [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx,  hy, -hz], [-hx,  hy, -hz],
        [-hx, -hy,  hz], [ hx, -hy,  hz], [ hx,  hy,  hz], [-hx,  hy,  hz],
    ], dtype=float)

    # 12 triangles (CCW outward normals)
    faces = [
        [0, 2, 1], [0, 3, 2],  # Bottom (-Z)
        [4, 5, 6], [4, 6, 7],  # Top (+Z)
        [0, 1, 5], [0, 5, 4],  # Front (-Y)
        [2, 3, 7], [2, 7, 6],  # Back (+Y)
        [0, 4, 7], [0, 7, 3],  # Left (-X)
        [1, 2, 6], [1, 6, 5],  # Right (+X)
    ]

    meta = {
        "defect_type": defect_type,
        "is_good": (defect_type == "good"),
        "dims": [2 * hx, 2 * hy, 2 * hz],
        "defect_local_pos": np.array([0.0, 0.0, 0.0]),
        "defect_local_normal": np.array([0.0, 0.0, 1.0]),
        "grasp_offset": np.array([0.0, 0.0, 0.0]),
        "damage_desc": "None (Intact Procedural Standard Brick)",
    }

    if defect_type == "good":
        _write_obj(filepath, verts, faces)
        return meta

    elif defect_type == "corner_chip":
        # Pick one of the 4 top corners (indices 4, 5, 6, 7) and bevel/chip it inward
        corner_idx = int(rng.choice([4, 5, 6, 7]))
        orig_v = verts[corner_idx].copy()
        chip_x = rng.uniform(0.035, 0.065)
        chip_y = rng.uniform(0.035, 0.055)
        chip_z = rng.uniform(0.025, 0.040)

        verts[corner_idx, 0] -= np.sign(orig_v[0]) * chip_x
        verts[corner_idx, 1] -= np.sign(orig_v[1]) * chip_y
        verts[corner_idx, 2] -= np.sign(orig_v[2]) * chip_z

        normal = np.array([np.sign(orig_v[0]), np.sign(orig_v[1]), np.sign(orig_v[2])], dtype=float)
        normal /= np.linalg.norm(normal)

        meta["defect_local_pos"] = orig_v * 0.7
        meta["defect_local_normal"] = normal
        meta["grasp_offset"] = np.array([-np.sign(orig_v[0]) * 0.025, 0.0, 0.0])
        meta["damage_desc"] = f"Procedural Corner Chip ({int(chip_x*1000)}x{int(chip_y*1000)}x{int(chip_z*1000)}mm)"

    elif defect_type == "center_crack":
        # Create a V-notch / transverse crack across the top (+Z) face
        crack_w = rng.uniform(0.025, 0.040)
        crack_d = rng.uniform(0.030, 0.042)
        crack_x = rng.uniform(-0.020, 0.020)

        verts = np.vstack([
            verts,
            [crack_x - crack_w / 2, -hy, hz],               # 8
            [crack_x - crack_w / 2,  hy, hz],               # 9
            [crack_x,               -hy, hz - crack_d],     # 10 (crack bottom front)
            [crack_x,                hy, hz - crack_d],     # 11 (crack bottom back)
            [crack_x + crack_w / 2, -hy, hz],               # 12
            [crack_x + crack_w / 2,  hy, hz],               # 13
        ])
        faces = [
            [0, 2, 1], [0, 3, 2],
            [4, 8, 9], [4, 9, 7],
            [8, 10, 11], [8, 11, 9],
            [10, 12, 13], [10, 13, 11],
            [12, 5, 6], [12, 6, 13],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ]
        meta["defect_local_pos"] = np.array([crack_x, 0.0, hz])
        meta["defect_local_normal"] = np.array([0.0, 0.0, 1.0])
        meta["grasp_offset"] = np.array([0.045 if crack_x <= 0 else -0.045, 0.0, 0.0])
        meta["damage_desc"] = f"Procedural Center Crack ({int(crack_w*1000)}x{int(crack_d*1000)}mm)"

    elif defect_type == "half_broken":
        # Truncate brick length to 45%-60% of original length
        rem_ratio = rng.uniform(0.45, 0.60)
        side = rng.choice([-1.0, 1.0])
        if side > 0:
            verts[[1, 2, 5, 6], 0] = -hx + (2 * hx * rem_ratio)
            normal = np.array([1.0, 0.0, 0.0])
        else:
            verts[[0, 3, 4, 7], 0] = hx - (2 * hx * rem_ratio)
            normal = np.array([-1.0, 0.0, 0.0])

        meta["defect_local_pos"] = np.array([0.0, 0.0, 0.0])
        meta["defect_local_normal"] = normal
        meta["always_visible_aspect"] = True
        meta["damage_desc"] = f"Procedural Half-Broken Brick ({int(rem_ratio*100)}% remaining)"

    elif defect_type == "diagonal_fracture":
        # Shear one end diagonally (25-35% material removed)
        shear_x = rng.uniform(0.050, 0.080)
        verts[1, 0] -= shear_x
        verts[5, 0] -= shear_x * 1.15
        normal = np.array([0.707, -0.707, 0.0])
        meta["defect_local_pos"] = np.array([hx - shear_x / 2, -hy / 2, 0.0])
        meta["defect_local_normal"] = normal
        meta["always_visible_aspect"] = True
        meta["damage_desc"] = f"Procedural Diagonal Fracture ({int(shear_x*1000)}mm shear)"

    _write_obj(filepath, verts, faces)
    return meta


def add_procedural_bricks(spec, n_bricks=16, good_prob=0.5, seed=None):
    """
    Generates `n_bricks` unique procedural brick meshes in Python, registers them
    in MuJoCo's MjSpec, and returns `brick_registry` (dict mapping brick_idx -> metadata).
    """
    rng = np.random.default_rng(seed)
    brick_registry = {}
    defect_choices = ["corner_chip", "center_crack", "half_broken", "diagonal_fracture"]

    for i in range(n_bricks):
        is_good = rng.random() < good_prob
        d_type = "good" if is_good else str(rng.choice(defect_choices))

        obj_path = str(PROC_MESH_DIR / f"proc_brick_{i}.obj")
        meta = generate_procedural_brick_mesh(obj_path, defect_type=d_type, rng=rng)
        meta["brick_idx"] = i
        meta["name"] = f"Brick #{i} ({d_type})"
        brick_registry[i] = meta

        mesh_name = f"proc_brick_mesh_{i}"
        spec.add_mesh(name=mesh_name, file=obj_path)

        body = spec.worldbody.add_body(name=f"brick_body_{i}", pos=[-4.0, -0.4 + 0.3 * i, 0.3])
        body.add_freejoint(name=f"brick_joint_{i}")
        body.add_geom(
            name=f"brick_geom_{i}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            density=2092.95,
            condim=4,
            friction=[1.5, 0.05, 0.001],
            rgba=[188/255, 74/255, 60/255, 1.0]
        )

    return brick_registry


def is_defect_visible_to_camera(data, camera_name, brick_idx, brick_meta):
    """
    Mathematically checks if a damaged brick's defect is facing the camera.
    Returns:
        visible_defect (bool): True if the brick is damaged AND the defect face
                               is oriented toward the camera.
        alignment_score (float): Cosine similarity between defect outward normal and camera ray.
    """
    if brick_meta["is_good"]:
        return False, 0.0

    if brick_meta.get("always_visible_aspect", False):
        return True, 1.0

    body = data.body(f"brick_body_{brick_idx}")
    R_brick = body.xmat.reshape(3, 3)
    p_brick = body.xipos

    cam = data.camera(camera_name)
    p_cam = cam.xpos

    n_world = R_brick @ brick_meta["defect_local_normal"]
    p_defect_world = p_brick + R_brick @ brick_meta["defect_local_pos"]

    to_cam = p_cam - p_defect_world
    to_cam /= (np.linalg.norm(to_cam) + 1e-8)

    cos_angle = float(np.dot(n_world, to_cam))
    return (cos_angle > 0.18), cos_angle