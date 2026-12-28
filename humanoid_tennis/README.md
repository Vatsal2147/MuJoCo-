# Humanoid tennis for Windows

From mujoco_sim in PowerShell run either command.

    .\.venv\Scripts\python.exe .\humanoid_tennis\play.py humanoid
    .\.venv\Scripts\python.exe .\humanoid_tennis\play.py g1

Use --speed 1 for real time if the machine keeps up. Default is half speed.
Append --test for headless contact and movement tests.

Focus the viewer. Tap Z to feed toward blue or X toward red. R resets.
Hold keys to adjust pose. Release to keep that pose. Directions are player-relative.

| Action | Red (-X end) | Blue (+X end) |
|---|---|---|
| Left / right | A / D | J / L |
| Toward table / back | W / S | I / K |
| Raise / lower shoulder trajectory | Q / E | U / O |
| Swing / retract with elbow adjustment | F / G | H / N |

Try a centered feed first. The neutral stance returns it. Reset before a new
feed to restore that stance. Feeds are scripted practice shots, not legal serves.
Some keys also activate MuJoCo viewer shortcuts. Close the window to quit.

The script reads ../rail_robot_model/rails.xml at startup. Keep that file and
the assets directory in place. Only ball, court and paddles interact. Root
translations slide the feet. The controller prescribes joint positions and
velocities each physics step, overriding robot dynamics. No walking, balance,
joint torque control, scoring, automatic opponent or hardware interface.
The two arm controls share shoulder motion. Extreme poses may clip the table.

## Model sources

- [MuJoCo humanoid](https://github.com/google-deepmind/mujoco/tree/main/model/humanoid), Apache 2.0, see LICENSE-mujoco.
- [Unitree G1 29 DOF revision 1.0](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1), see LICENSE for Unitree terms.

Original XML and meshes are stored locally. The script duplicates and renames
the bodies in memory, replaces the environment and controls, disables body
collisions and attaches a paddle to each right hand.
