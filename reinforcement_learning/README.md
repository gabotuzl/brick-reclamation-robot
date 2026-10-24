### Roadmap for RL

Essentially the goal is to train a policy (using PPO most likely) to perform the grasping maneuver of the bricks, whether broken or not. The pose estimator will give an approximate pose for the brick, and the robot's end effector must move to that position with a slight offset to not crash into the pile. Then the policy will be activated to attempt grasping of the chosen brick, aided by the RGB wrist camera on the robot. Once the brick is correctly grasped, it moves on to another phase (brick classifcation and sorting).

The RL scheme will involve:
- making the gymnasium environment with the ur10e robot, robotiq 2f85 gripper and the bricks.
- curriculum training on the grasping:
    - grab a single perfect brick in a set position
    - grab a single perfect brick in a randomized position
    - grab any type of brick in a randomized position 
    - grab a specific brick from a small pile of bricks
    - grab a specific brick from a pile of bricks
- reward design based on the task at hand ^^^

Each of the specific tasks for the curriculum will require setting up a new environment, since the scene and the rewards will be different. This will be straightforward by simply using the same scene and initializing it in a specific way before compiling the mujoco model and data.