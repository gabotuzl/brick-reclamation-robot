import numpy as np
import mujoco


def brick_labels_pose_estimator(model, data, renderer, n_bricks, save_path, min_pixels=200):
    renderer.update_scene(data, camera='overview')
    renderer.enable_segmentation_rendering()
    seg = renderer.render()[:, :, 0]          # disregards the TYPE of the geom, and takes id only. So a HxW size array with each value being the id of the geom 
    renderer.disable_segmentation_rendering()

    cam = data.camera('overview')
    R_cam = cam.xmat.reshape(3, 3)            # camera orientation in worldframe
    p_cam = cam.xpos                          # camera position in worldframe

    inst_map = np.full(seg.shape, -1, dtype=np.int16)   # brick index per pixel, -1 = not a brick. Same as seg but doesn't include robot, floor, etc
    labels = []
    for i in range(n_bricks):
        name = f"brick_body_{i}"
        geom = model.geom(f"brick_geom_{i}")
        vis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"brick_vis_{i}")
        defect_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"brick_defect_{i}")

        mask = seg == vis_id
        if defect_id >= 0:                 # this brick has a defect geom
            mask |= seg == defect_id
        inst_map[mask] = i

        pixels = int(mask.sum())
        body = data.body(name)
        labels.append({
            "name": name,
            "mesh": model.mesh(int(geom.dataid[0])).name,
            "rot": R_cam.T @ body.xmat.reshape(3, 3),   # rotation in camera frame
            "pos": R_cam.T @ (body.xpos - p_cam),       # position in camera frame
            "pixels": pixels,
            "visible": pixels >= min_pixels,
        })

    # Saving this data as compressed .npz in data/pose_estimation/brick_labels/labels_{c}_{v}
    np.savez_compressed(
        save_path,
        inst_map=inst_map,                                    # (H, W), brick index per pixel, -1 = none
        names=np.array([l["name"] for l in labels]),
        mesh=np.array([l["mesh"] for l in labels]),
        pos=np.array([l["pos"] for l in labels]),             # (N, 3)
        rot=np.array([l["rot"] for l in labels]),             # (N, 3, 3)
        pixels=np.array([l["pixels"] for l in labels]),       # (N,)
        visible=np.array([l["visible"] for l in labels]),     # (N,)
    )
    
def brick_labels_wrist_classifier(model, data, renderer, target, save_path, min_pixels=20, camera='wrist_cam'):
    """Labels for one image of the target brick (brick_body_{target}) from `camera` (the wrist camera by default)."""
    renderer.update_scene(data, camera=camera)
    renderer.enable_segmentation_rendering()
    seg = renderer.render()[:, :, 0]          # HxW array, each value is the id of the geom seen there
    renderer.disable_segmentation_rendering()

    geom = model.geom(f"brick_geom_{target}")
    vis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"brick_vis_{target}")
    defect_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"brick_defect_{target}")  # -1 for good bricks

    defect_mask = (seg == defect_id) if defect_id >= 0 else np.zeros(seg.shape, bool)
    mask = (seg == vis_id) | defect_mask      # every visible pixel of the target brick
    defect_pixels = int(defect_mask.sum())

    # Saving as compressed .npz, same as the pose-estimator labels
    np.savez_compressed(
        save_path,
        mask=mask,                                              # (H, W), True where the target brick is
        name=f"brick_body_{target}",
        mesh=model.mesh(int(geom.dataid[0])).name,              # library brick, e.g. "damaged_0137_full"
        damaged=defect_id >= 0,                                 # ground truth: is the brick damaged at all
        defect_pixels=defect_pixels,
        defect_visible=defect_pixels >= min_pixels,             # can the camera see the damage
    )

def overview_camera_snapshot(data, renderer):
    # Takes a picture with the overview camera, as well as the depth.
    renderer.update_scene(data, camera='overview')
    rgb_overview = renderer.render()

    renderer.enable_depth_rendering()
    depth_overview = renderer.render()
    renderer.disable_depth_rendering()

    return rgb_overview, depth_overview

def wrist_camera_snapshot(data, renderer):
    renderer.update_scene(data, camera='wrist_cam')
    rgb_wrist = renderer.render()
    return rgb_wrist