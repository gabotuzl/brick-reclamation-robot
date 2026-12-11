import time
import mujoco


def run_viewer(model, data):
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.time()
            with viewer.lock():
                yield                      # All the components of the simulator run here (found in main.py)
            mujoco.mj_step(model, data)
            viewer.sync()
            wait = model.opt.timestep - (time.time() - start)
            if wait > 0:
                time.sleep(wait)