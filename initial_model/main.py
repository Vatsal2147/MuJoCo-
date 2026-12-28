
import mujoco
import mujoco.viewer
import numpy as np
import time

model = mujoco.MjModel.from_xml_path(
    "models/table_tennis.xml"
)

data = mujoco.MjData(model)

reset_requested = False


def keyboard_callback(keycode):
    global reset_requested

    if keycode == ord('R'):
        reset_requested = True


def reset_simulation():
    mujoco.mj_resetData(model, data)

    ball_joint = model.joint("ball_joint")
    ball_dof = ball_joint.dofadr[0]

    data.qvel[ball_dof] = 1.0

    mujoco.mj_forward(model, data)


reset_simulation()

with mujoco.viewer.launch_passive(
    model,
    data,
    key_callback=keyboard_callback
) as viewer:

    while viewer.is_running():

        if reset_requested:
            reset_simulation()
            reset_requested = False

        data.ctrl[0] = 0.3 * np.sin(data.time * 2)

        mujoco.mj_step(model, data)

        viewer.sync()

        time.sleep(0.002)
