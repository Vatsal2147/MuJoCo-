"""Rail-only benchmark. Run with python match.py --train 8 --pairs 4."""
import argparse
from collections import Counter
import numpy as np
import sim as s

class RailMPC:
    """Condensed 18-step quadratic tracking and command-change cost."""
    def __init__(self):
        dt, n = 0.01, 18
        mass = s.model.body_subtreemass[s.model.body("p1_base").id]
        a, b = mass/(mass+dt*480), dt*7500/(mass+dt*480)
        A = np.array([[1-dt*b, dt*a], [-b, a]])
        F, H = np.eye(2), np.zeros((2,n))
        free, effect = [], []
        for k in range(n):
            F, H = A@F, A@H
            H[:,k] += [dt*b,b]
            free.append(F[0].copy())
            effect.append(H[0].copy())
        self.F, H = np.array(free), np.array(effect)
        D = np.eye(n)-np.eye(n,k=-1)
        self.K = np.linalg.solve(H.T@H+.08*D.T@D,
                                 np.column_stack((H.T,.08*D[0])))[0]

    def command(self, target, q, v, prev):
        return self.K @ np.r_[target-self.F@[q,v],prev]


class Referee:
    """Side 0 is left. A serve must bounce on both halves."""
    def __init__(self, server):
        self.hitter = server
        self.phase = "own"
        self.hits = 0
        self.let = False

    def event(self, name, side):
        other = 1-self.hitter
        if name.startswith("net"):
            self.let = self.hits == 0
        elif name == "table_top":
            if self.phase == "hit":
                return self.hitter, "double bounce"
            if self.phase == "own":
                if side != self.hitter:
                    return other, "serve fault"
                self.phase = "across"
            elif side != other:
                return other, "wrong half"
            elif self.let:
                return None, "let"
            else:
                self.phase = "hit"
        elif name in ("p1_blade","p2_blade"):
            player = int(name[1])-1
            if player != other or self.phase != "hit":
                return 1-player, "illegal hit"
            self.hitter, self.phase = player, "across"
            self.hits += 1
        elif name == "out":
            if self.phase == "hit":
                return self.hitter, "miss"
            return other, "serve fault" if not self.hits else "out"


def point(seed, policies, limit=18):
    s.serve(seed)
    # Reproducible feeds across the table. Both policies see identical launches.
    rng = np.random.default_rng(seed)
    s.d.qpos[1] = rng.uniform(-.32,.32)
    s.d.qvel[1] = (rng.uniform(-.69,.69)-s.d.qpos[1])/.82
    s.mj.mj_forward(s.model,s.d)
    ref = Referee(seed%2)
    d = s.d
    ball = s.model.geom("ball_geom").id
    previous = set()
    commands = [0.,0.]
    for frame in range(int(limit/(4*s.DT))):
        for i, robot in enumerate(s.robots):
            robot.update()
            j = robot.ctrl.start
            if frame%5 == 0:
                u = policies[i].command(d.ctrl[j],d.qpos[7+j],d.qvel[6+j],commands[i])
                commands[i] = float(np.clip(u,-.85,.85))
            d.ctrl[j] = commands[i]
        for _ in range(4):
            s.mj.mj_step(s.model,d)
            now = {s.model.geom(int(a+b-ball)).name for a,b in
                   ((c.geom1,c.geom2) for c in d.contact) if ball in (a,b)}
            x, y, z = d.qpos[:3]
            side = int(x>0)
            for name in sorted(now-previous):
                result = ref.event(name,side)
                if result:
                    return (*result,ref.hits)
            if "table_top" in previous-now and ref.phase == "hit":
                s.robots[1-ref.hitter].plan_return()
            previous = now
            if z<.52 or abs(x)>2.25:
                return (*ref.event("out",side),ref.hits)
    return None,"timeout",ref.hits


class RailRL:
    """First-visit Monte Carlo control. Actions scale the remaining rail error."""
    gains = np.array([1.,0.,.2,1.3,1.8])

    def __init__(self):
        self.rng = np.random.default_rng(42)
        self.q = np.zeros((3,3,5))
        self.n = np.zeros_like(self.q)
        self.pending = set()
        self.training = True
        self.hold = 0

    def command(self,target,q,v,prev):
        error = target-q
        state = (int(np.digitize(abs(error),[.025,.15])),
                 int(np.digitize(v*np.sign(error),[-.1,.1])))
        values = self.q[state]
        a = int(values.argmax())
        if self.hold > 0:
            self.hold -= 1
            a = self.action
        else:
            if self.training:
                a = int(self.rng.integers(5) if self.rng.random()<.15 else
                        self.rng.choice(np.flatnonzero(values==values.max())))
                self.pending.add((*state,a))
            self.action, self.hold = a, 14
        return q+self.gains[a]*error

    def finish(self,reward):
        for k in self.pending:
            self.n[k] += 1
            self.q[k] += (reward-self.q[k])/self.n[k]
        self.pending.clear()


def check_rules():
    for server in (0,1):
        receiver = 1-server
        first = ("table_top",server)
        second = ("table_top",receiver)
        hit = (f"p{receiver+1}_blade",receiver)
        out = ("out",0)
        cases = [
            ([second],(receiver,"serve fault")),
            ([first,second,out],(server,"miss")),
            ([first,second,second],(server,"double bounce")),
            ([first,second,hit,out],(server,"out")),
            ([first,second,hit,first,out],(receiver,"miss")),
            ([first,hit],(server,"illegal hit")),
            ([first,("net",0),second],(None,"let")),
        ]
        for events,expected in cases:
            ref = Referee(server)
            for event in events[:-1]:
                assert ref.event(*event) is None
            assert ref.event(*events[-1]) == expected
    print("14 referee checks passed")


def main():
    check_rules()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",type=int,default=8)
    parser.add_argument("--pairs",type=int,default=4)
    args = parser.parse_args()
    rl, mpc = RailRL(), RailMPC()
    scores = Counter(RL=0,MPC=0,timeout=0,let=0)
    for i in range(args.train):
        rl.hold = 0
        side = (i//2)%2
        winner,reason,hits = point(i,[rl,mpc] if side==0 else [mpc,rl])
        if winner is None:
            rl.pending.clear()
        else:
            rl.finish(1 if winner==side else -1)
    print("Training state-action updates:",int(rl.n.sum()))
    rl.training = False
    for i in range(args.pairs):
        for order in (("RL","MPC"),("MPC","RL")):
            rl.hold = 0
            policies = [rl if name=="RL" else mpc for name in order]
            winner,reason,hits = point(args.train+100+i,policies)
            result = reason if winner is None else order[winner]
            scores[result] += 1
            print(i+1,*order,"=>",result,reason,hits,"legal paddle hits")
    print(dict(scores))


if __name__ == "__main__":
    main()
