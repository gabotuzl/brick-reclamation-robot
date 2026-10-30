import numpy as np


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
        mask = seg == geom.id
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
    
def brick_labels_classifier(model, data, renderer, n_bricks, save_path):
    renderer.update_scene(data, camera='wrist_cam')
    renderer.enable_segmentation_rendering()
    seg = renderer.render()[:, :, 0]          # disregards the TYPE of the geom, and takes id only. So a HxW size array with each value being the id of the geom 
    renderer.disable_segmentation_rendering()

    cam = data.camera('wrist_cam')
    R_cam = cam.xmat.reshape(3, 3)            # camera orientation in worldframe
    p_cam = cam.xpos                          # camera position in worldframe

    inst_map = np.full(seg.shape, -1, dtype=np.int16)   # brick index per pixel, -1 = not a brick. Same as seg but doesn't include robot, floor, etc
    labels = []
    for i in range(n_bricks):
        name = f"brick_body_{i}"
        geom = model.geom(f"brick_geom_{i}")
        mask = seg == geom.id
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