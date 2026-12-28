"""Two independent rail robots. All distances in metres, joint angles in radians."""
import argparse
import time
from math import acos, atan2, sin, cos, hypot, sqrt
from pathlib import Path

import mujoco as mj
import numpy as np

model = mj.MjModel.from_xml_path(str(Path(__file__).with_name("rails.xml")))
d = mj.MjData(model)
DT = model.opt.timestep
G = 9.81
CONTACT = 1.47


def pose(y, reach, z, pitch, yaw):
    # Remove the wrist-to-ball offset before solving the planar two-link arm.
    x = reach - .167*cos(pitch)*cos(yaw)
    h = z - .70 - .167*sin(pitch)*cos(yaw)
    elbow = -acos(max(-.98, min(.98, (x*x+h*h-.48**2-.42**2)/(2*.48*.42))))
    shoulder = atan2(h,x) - atan2(.42*sin(elbow), .48+.42*cos(elbow))
    return np.array([max(-.85,min(.85,y-.167*sin(yaw))), shoulder, elbow,
                     pitch-shoulder-elbow, yaw])


class Robot:
    def __init__(self, name, sign):
        self.name, self.sign = name, sign
        start = model.actuator(name+"_rail_act").id
        self.ctrl = slice(start,start+5)
        self.plan = None
        self.ready = pose(0,.49,1.03,.12,0)
        d.qpos[7+start:12+start] = self.ready
        d.ctrl[self.ctrl] = self.ready

    def plan_return(self):
        s = self.sign
        x,y,z = d.qpos[:3]
        vx,vy,vz = d.qvel[:3]
        t = (-s*CONTACT-x)/vx
        if not .035 < t < .6:
            return
        y = s*(y+vy*t)
        z += vz*t-G*t*t/2
        vz -= G*t
        # Aim for a bounce 90 cm beyond the net, alternating across the centre.
        flight = (CONTACT+.90)/4.5
        delta = np.array([4.5-s*vx, (-.18-y)/flight-s*vy,
                          (.78-z)/flight+G*flight/2-vz])
        length = np.linalg.norm(delta)
        nx,ny,nz = delta/length
        speed = length/1.90 + nx*s*vx + ny*s*vy + nz*vz
        self.plan = (d.time+t,y,z,atan2(nz,nx),atan2(ny,hypot(nx,nz)),speed/nx)

    def update(self):
        if self.plan:
            hit,y,z,pitch,yaw,v = self.plan
            u = d.time-hit
            if u < .09:
                reach = 2.04-CONTACT + v*max(-.085,min(.055,u))
                q = pose(y,reach,z,pitch,yaw)
                if -.085 <= u <= .055:
                    dq = (pose(y,reach+.001*v,z,pitch,yaw)-q)*1000
                    q += dq*np.array([.064,.0275,.02174,.0147,.0147])
                d.ctrl[self.ctrl] = q
                return
            self.plan = None
        x,y = d.qpos[:2]
        vx,vy = d.qvel[:2]
        q = self.ready.copy()
        if vx*self.sign < -.1:
            t = (-self.sign*CONTACT-x)/vx
            q[0] = max(-.85,min(.85,self.sign*(y+vy*t)))
        d.ctrl[self.ctrl] = q


def serve(index):
    global robots, previous, hits
    mj.mj_resetData(model,d)
    s = (-1)**index
    d.qpos[:3] = [-1.18*s,.12*sin(index+1),1.10]
    d.qvel[:3] = [3.25*s,.12*cos(index),-1.4]
    robots = [Robot("p1",1),Robot("p2",-1)]
    previous, hits = set(), []
    mj.mj_forward(model,d)


def advance(debug=False):
    global previous
    for robot in robots:
        robot.update()
    for _ in range(4):
        mj.mj_step(model,d)
        now = {model.geom(g).name for c in d.contact for g in c.geom if g != model.geom("ball_geom").id}
        for name in previous-now:
            if debug:
                print(round(d.time,3),name,d.qpos[:3].round(3),d.qvel[:3].round(3))
            if name == "table_top" and d.qpos[0]*d.qvel[0] > 0:
                robots[int(d.qpos[0]>0)].plan_return()
            if name.endswith("_blade"):
                hits.append(name)
        previous = now
    return d.qpos[2]<.52 or abs(d.qpos[0])>2.25 or d.time>18


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=int, default=0, metavar="POINTS")
    parser.add_argument("--debug",action="store_true")
    args = parser.parse_args()
    if args.test:
        for i in range(args.test):
            serve(i)
            while not advance(args.debug):
                pass
            print("Point",i+1,len(hits),"paddle contacts")
        return
    from mujoco import viewer
    i = 0
    serve(i)
    with viewer.launch_passive(model,d,show_left_ui=False,show_right_ui=False) as window:
        while window.is_running():
            start = time.perf_counter()
            for _ in range(5):
                if advance(args.debug):
                    print("Point",i+1,len(hits),"paddle contacts")
                    i += 1
                    serve(i)
            window.sync()
            time.sleep(max(0,20*DT-(time.perf_counter()-start)))


if __name__ == "__main__":
    main()

