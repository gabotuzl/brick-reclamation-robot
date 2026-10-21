import numpy as np


def brick_labels(model, data, renderer, n_bricks, save_path, min_pixels=200):
    renderer.update_scene(data, camera='overview')
    renderer.enable_segmentation_rendering()
    seg = renderer.render()[:, :, 0]          # disregards the TYPE of the geom, and takes id only. So a HxW size array with each value being the id of the geom 
    renderer.disable_segmentation_rendering()

    cam = data.camera('overview')
    R_cam = cam.xmat.reshape(3, 3)            # camera orientation in worldframe
    p_cam = cam.xpos                          # camera position in worldframe

    labels = []
    for i in range(n_bricks):
        name = f'brick_body_{i}'
        pixels = int((seg == model.geom(f"brick_geom_{i}").id).sum()) # Counts the pixels of the brick from the overview camera's image
        body = data.body(name)

        labels.append({
            "name": name,
            "rot": R_cam.T @ body.xmat.reshape(3, 3),   # rotation of the brick in the camera frame
            "pos": R_cam.T @ (body.xpos - p_cam),       # position ^
            "pixels": pixels,
            "visible": pixels >= min_pixels,
        })

    # Saving this data as .npz in data/brick_labels{c}
    np.savez(
        save_path,
        names=np.array([l["name"] for l in labels]),
        pos=np.array([l["rot"] for l in labels]),          # (N, 3)
        quat=np.array([l["pos"] for l in labels]),        # (N, 4)
        pixels=np.array([l["pixels"] for l in labels]),    # (N,)
        visible=np.array([l["visible"] for l in labels]),  # (N,)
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