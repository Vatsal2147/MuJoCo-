"""Two-player tennis with prescribed humanoid motion and a dynamic ball."""
import argparse
from copy import deepcopy
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent


def scene(kind):
    g1 = kind == "g1"
    xml = ET.parse(HERE / (kind + ".xml")).getroot()
    court = ET.parse(HERE.parent / "rail_robot_model/rails.xml")
    world = xml.find("worldbody")
    robot = world.find("body")
    world.clear()
    for tag in ("option", "visual", "statistic", "actuator", "contact",
                "tendon", "sensor", "keyframe"):
        for node in xml.findall(tag):
            xml.remove(node)
    for tag in ("option", "visual", "statistic"):
        xml.append(court.find(tag))
    xml.find("statistic").set("extent", "4.6")
    if g1:
        xml.find("compiler").set("meshdir", str(HERE / "assets"))
    else:
        for item in xml.findall("asset/*[@name='grid']"):
            xml.find("asset").remove(item)
    xml.find("asset").extend(court.find("asset"))
    bounce = court.find("default/geom").attrib
    for item in court.find("worldbody"):
        if item.get("name") == "p1_station":
            break
        world.append(item)
    for geom in world.iter("geom"):
        geom.attrib.update(bounce)
    for i, prefix in enumerate(("red", "blue")):
        body = deepcopy(robot)
        for node in body.iter():
            if "name" in node.attrib:
                node.set("name", prefix + "_" + node.get("name"))
            if node.tag == "geom":
                node.attrib.update(contype="0", conaffinity="0")
        hand = "right_wrist_yaw_link" if g1 else "hand_right"
        grip = body.find(f".//body[@name='{prefix}_{hand}']")
        offset = ".13" if g1 else ".07"
        ET.SubElement(grip, "geom", type="capsule", size=".014",
                      fromto=f"{offset} 0 .04 {offset} 0 -.21" if not g1 else f"{offset} 0 -.04 {offset} 0 .06",
                      contype="0", conaffinity="0", rgba=".45 .25 .12 1")
        ET.SubElement(grip, "geom", name=prefix, type="cylinder",
                      pos=f"{offset} 0 -.28" if not g1 else f"{offset} 0 .125", size=".095 .008",
                      zaxis="1 -.175 .39" if g1 else "1 0 .35", mass=".16", priority="2",
                      rgba=".1 .45 1 1" if i else "1 .12 .08 1", **bounce)
        world.append(body)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class Game:
    def __init__(self, kind):
        self.model = m = scene(kind)
        self.data = mj.MjData(m)
        self.g1 = kind == "g1"
        self.pose = m.qpos0.copy()
        self.controls = np.zeros((2, 4))
        self.roots = []
        for i, color in enumerate(("red", "blue")):
            root = "floating_base_joint" if self.g1 else "root"
            arm = (["right_shoulder_pitch_joint", "right_elbow_joint"] if self.g1
                   else ["shoulder2_right", "elbow_right"])
            self.roots.append([m.joint(color+"_"+n).qposadr[0] for n in [root]+arm])
        self.update_pose()
        self.data.qpos[:] = self.pose
        mj.mj_forward(m, self.data)

    def update_pose(self):
        for i, (root, shoulder, elbow) in enumerate(self.roots):
            side, reach, lift, swing = self.controls[i]
            sign = 1 - 2*i
            self.pose[root:root+2] = sign * np.array([reach-(1.96 if self.g1 else 1.82), side+(.11 if self.g1 else .21)])
            if i:
                self.pose[root+3:root+7] = [0, 0, 0, 1]
            angle = (-.68 - lift - swing if self.g1 else -.52 + lift + swing)
            self.pose[shoulder] = angle
            self.pose[elbow] = -angle + swing * (.65 if self.g1 else -.65)

    def serve(self, direction):
        d = self.data
        d.qpos[:7] = [-direction*.95, 0, 1.04, 1, 0, 0, 0]
        d.qvel[:6] = [direction*3.5, 0, 1.35, 0, 0, 0]

    def step(self, inputs):
        m, d = self.model, self.data
        dt = m.opt.timestep
        old = self.pose.copy()
        self.controls += inputs * np.array([1.4, .7, 1.5, 5]) * dt
        np.clip(self.controls, [-.95, -.32, -.35, -.20],
                [.95, .18, .35, .26], out=self.controls)
        self.update_pose()
        d.qpos[7:] = old[7:]
        velocity = np.empty(m.nv)
        mj.mj_differentiatePos(m, velocity, dt, old, self.pose)
        d.qvel[6:] = velocity[6:]
        mj.mj_step(m, d)


def check(kind):
    game = Game(kind)
    m, d = game.model, game.data
    idle = np.zeros((2, 4))
    assert m.joint("ball_free").qposadr[0] == 0
    for direction, color in [(-1, "red"), (1, "blue")]:
        game.serve(direction)
        hits = set()
        for _ in range(2900):
            game.step(idle)
            for contact in d.contact:
                hits.update(m.geom(int(j)).name for j in contact.geom)
        assert {"table_top", color} <= hits and "net" not in hits, hits
        assert direction*d.qpos[0] < 0 and np.isfinite(d.qpos).all()
    for player, color in enumerate(("red", "blue")):
        for axis in range(4):
            before = d.geom(color).xpos.copy()
            keys = idle.copy()
            keys[player, axis] = 1
            for _ in range(150):
                game.step(keys)
            assert np.linalg.norm(d.geom(color).xpos-before) > .001
            for _ in range(150):
                game.step(-keys)
    assert not any(w.number for w in d.warning)
    print(kind, "passed both returns and eight movement checks")


def run(kind, speed):
    import ctypes
    import os
    import mujoco.viewer
    user = ctypes.windll.user32

    def down(key):
        return int(bool(user.GetAsyncKeyState(ord(key)) & 0x8000))

    game = Game(kind)
    with mujoco.viewer.launch_passive(game.model, game.data) as viewer:
        viewer.opt.geomgroup[3] = 0
        last = time.perf_counter()
        pending = 0
        previous = set()
        while viewer.is_running():
            pid = ctypes.c_ulong()
            user.GetWindowThreadProcessId(user.GetForegroundWindow(), ctypes.byref(pid))
            active = pid.value == os.getpid()
            pressed = {k for k in "ZXR" if active and down(k)}
            keys = np.zeros((2, 4))
            if active:
                for i, layout in enumerate(("ADWSQEFG", "JLIKUOHN")):
                    for j in range(4):
                        keys[i, j] = down(layout[2*j])-down(layout[2*j+1])
            now = time.perf_counter()
            pending += min(.05, now-last)*speed
            last = now
            with viewer.lock():
                for key in pressed-previous:
                    if key == "R":
                        mj.mj_resetData(game.model, game.data)
                        game.controls.fill(0)
                        game.update_pose()
                        game.data.qpos[:] = game.pose
                    else:
                        game.serve(1 if key == "Z" else -1)
                previous = pressed
                while pending >= game.model.opt.timestep:
                    game.step(keys)
                    pending -= game.model.opt.timestep
                mj.mj_forward(game.model, game.data)
            viewer.sync()
            time.sleep(.004)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["humanoid", "g1"])
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--speed", type=float, default=.5)
    args = parser.parse_args()
    if args.test:
        check(args.model)
    elif args.speed > 0:
        run(args.model, args.speed)
    else:
        parser.error("speed must be positive")

