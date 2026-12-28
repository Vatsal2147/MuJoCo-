"""Run alongside sim.py. Each slider overrides only its own actuator."""
import time
import tkinter as tk
from queue import SimpleQueue
import numpy as np
import sim
from mujoco import viewer

LABELS = ["Rail", "Shoulder", "Elbow", "Wrist pitch", "Wrist yaw"]
KEYS = [("a d","s w","q e","z x","c v"),
        ("Left Right","Down Up","r f","n m","j k")]
UNITS = np.array([100] + [180/np.pi]*4)
LIMITS = sim.model.jnt_range[1:].reshape(2,5,2)
targets = np.full((2,5), np.nan)
held = set()
events = SimpleQueue()


class ControlledRobot(sim.Robot):
    def __init__(self, name, sign):
        super().__init__(name, sign)
        self.side = int(sign < 0)
        row = targets[self.side]
        # Keep manual targets through automatic serves.
        q = sim.d.qpos[7:].reshape(2,5)[self.side]
        np.copyto(q, row, where=np.isfinite(row))
        sim.d.ctrl[self.ctrl] = q

    def update(self):
        super().update()
        row = targets[self.side]
        np.copyto(sim.d.ctrl[self.ctrl], row, where=np.isfinite(row))


def adjust(i, j, direction):
    value = targets[i,j]
    if np.isnan(value):
        value = sim.d.qpos[7+i*5+j]
    targets[i,j] = np.clip(value + direction/UNITS[j], *LIMITS[i,j])


def release(i, j=slice(None)):
    targets[i,j] = np.nan
    held.clear()


def panel(root):
    root.title("Rail tennis  |  Live controls")
    root.attributes("-topmost", True)
    root.resizable(False, False)
    bg = "#121b27"
    root.configure(bg=bg)
    rows, bindings = [], {}
    def label(text, r, c, color="white", span=1):
        widget = tk.Label(root, text=text, bg=bg, fg=color, font=("Segoe UI",10))
        widget.grid(row=r,column=c,columnspan=span,sticky="w",padx=7,pady=3)
        return widget

    label("Drag or hold keys to take control. Auto releases a joint.",0,0,span=5)
    for i, color in enumerate(("#ff9865","#58dbea")):
        r = 1+i*7
        label(("P1   /   Orange","P2   /   Blue")[i],r,0,color,2)
        tk.Button(root,text="All auto",command=lambda i=i: release(i)).grid(
            row=r,column=3,columnspan=2,sticky="ew",padx=6,pady=5)
        for c, title in enumerate(("Joint","− / +","Target","Value","Mode")):
            label(title,r+1,c,"#a8bacd")
        for j, name in enumerate(LABELS):
            line = r+2+j
            pair = KEYS[i][j].split()
            for key, direction in zip(pair,(-1,1)):
                bindings[key.lower()] = (i,j,direction)
            label(name,line,0)
            label(" / ".join(pair).upper(),line,1,color)
            low,high = LIMITS[i,j]*UNITS[j]
            scale = tk.Scale(root,from_=low,to=high,resolution=-1,length=168,
                orient="horizontal",showvalue=False,bg=bg,troughcolor="#35475d",
                activebackground=color,highlightthickness=0,bd=0,sliderlength=15)
            scale.grid(row=line,column=2,pady=4)
            def drag(event,i=i,j=j,scale=scale):
                x0 = scale.coords(scale.cget("from"))[0]
                x1 = scale.coords(scale.cget("to"))[0]
                lo,hi = LIMITS[i,j]
                targets[i,j] = lo+(hi-lo)*np.clip((event.x-x0)/(x1-x0),0,1)
                scale.set(targets[i,j]*UNITS[j])
                return "break"
            scale.bind("<Button-1>",drag)
            scale.bind("<B1-Motion>",drag)
            value = label("",line,3)
            value.configure(width=9)
            button = tk.Button(root,width=7,command=lambda i=i,j=j:release(i,j))
            button.grid(row=line,column=4,padx=6)
            rows.append((i,j,scale,value,button,color))

    def press(event):
        key = event.keysym.lower()
        if key in bindings:
            if key not in held:
                adjust(*bindings[key])
            held.add(key)
            return "break"
    root.bind_all("<KeyPress>",press)
    root.bind_all("<KeyRelease>",lambda e: held.discard(e.keysym.lower()))
    root.bind("<FocusOut>",lambda e: held.clear())
    status = label("",15,0,span=5)
    def refresh(point):
        for i,j,scale,value,button,color in rows:
            manual = np.isfinite(targets[i,j])
            q = targets[i,j] if manual else sim.d.qpos[7+i*5+j]
            val = q*UNITS[j]
            scale.set(val)
            value.configure(text=f"{val:.1f}" + (" cm" if j==0 else "°"))
            button.configure(text="Auto ↺" if manual else "Auto",
                             bg=color if manual else "#dee6ee",
                             state="normal" if manual else "disabled")
        status.configure(text=f"Point {point+1}   •   {len(sim.hits)} hits   •   Colored buttons restore Auto")
    return bindings, refresh


def main():
    sim.Robot = ControlledRobot
    point = 0
    sim.serve(point)
    root = tk.Tk()
    bindings, refresh = panel(root)
    closing = False
    def close():
        nonlocal closing
        closing = True
    root.protocol("WM_DELETE_WINDOW",close)
    arrows = {262:"right",263:"left",264:"down",265:"up"}
    def viewer_key(code):
        events.put(arrows.get(code,chr(code).lower() if 0 <= code < 128 else ""))
    with viewer.launch_passive(sim.model,sim.d,key_callback=viewer_key,
                               show_left_ui=False,show_right_ui=False) as window:
        frame = 0
        while window.is_running() and not closing:
            start = time.perf_counter()
            root.update()
            while not events.empty():
                key = events.get()
                if key in bindings:
                    adjust(*bindings[key])
            for key in held:
                i,j,direction = bindings[key]
                adjust(i,j,direction*.55)
            for _ in range(5):
                if sim.advance():
                    point += 1
                    sim.serve(point)
            window.sync()
            if frame % 5 == 0:
                refresh(point)
            frame += 1
            time.sleep(max(0,20*sim.DT-(time.perf_counter()-start)))
    root.destroy()


if __name__ == "__main__":
    main()

