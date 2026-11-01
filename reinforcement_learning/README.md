### Roadmap for RL

Essentially the goal is to train a policy (using PPO most likely) to perform the grasping maneuver of the bricks, whether broken or not. The pose estimator will give an approximate pose for the brick, and the robot's end effector must move to that position with a slight offset to not crash into the pile. Then the policy will be activated to attempt grasping of the chosen brick, aided by the RGB wrist camera on the robot. Once the brick is correctly grasped, it moves on to another phase (brick classifcation and sorting).

The RL scheme will involve:
- making the gymnasium environment with the ur10e robot, robotiq 2f85 gripper and the bricks.
- curriculum training on the grasping:
    - grab a single perfect brick in a set fixed position and lift it slightly up
    - grab a single perfect brick in a random planar position and lift it slightly up
    - grab a single perfect brick in a 6 DOF randomized position and move it to a specified position near the pickup spot
    - grab any type of brick in a randomized position and move it anywhere in the workspace
    - grab a specific brick from a small pile of bricks and move it anywhere in the workspace
    - grab a specific brick from a pile of bricks and move it anywhere in the workspace
- Reward design will be gated depending on the phase of the task. First reach, then grasp, then lift and move.
    - First phase of reaching is measuring the distance between the pose and the gripper, the maximum reward is 1.
    - Second phase of grasping is measuring the force the gripper is exerting on the brick and making sure it is enough to lift it, maximum reward is 2 now.
    - Third phase of lifting and moving is measuring the distance between the current position of the brick and the desired position, max reward is 3 now.
    - All of this subtracted by small penalties to discourage bad behavior such as action rate, collisions, disturbing the pile erratically, etc.

Each of the specific tasks for the curriculum will require setting up a new environment, since the scene and the rewards will be different. This will be straightforward by simply using the same scene and initializing it in a specific way before compiling the mujoco model and data.