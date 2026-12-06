"""Native canvas views for 3-D specimen geometry and sampled results."""
import math
import tkinter as tk

import numpy as np

from .i18n import tr
from .project import quat_rotate

VIEW_BG = "#202b38"
VIEW_FG = "#c6d6e3"
PLOT_BG = "#ffffff"
PLOT_TEXT = "#52677b"
PLOT_GRID = "#e3eaf0"
TEAL = "#187289"
FONT = "Noto Sans CJK SC"
MONO = "DejaVu Sans Mono"


def ticks(low, high, count=5):
    if high <= low:
        pad = max(abs(low)*.1, .01)
        low, high = low-pad, high+pad
    power = 10 ** math.floor(math.log10((high-low) / count))
    step = next(n*power for n in (1, 2, 2.5, 5, 10) if n*power >= (high-low)/count)
    start = math.floor(low/step + 1e-9)
    stop = math.ceil(high/step - 1e-9)
    return np.arange(start, stop+1)*step


class SpecimenView(tk.Canvas):
    def __init__(self, owner):
        super().__init__(owner, background=VIEW_BG, highlightthickness=0, cursor="fleur")
        self.project = None
        self.states = None
        self.reference = None
        self.scale = None
        self.center = np.zeros(3)
        self.pan = np.zeros(2)
        self.yaw, self.pitch = -.35, .46
        self.zoom = 1.
        self.anchor = None
        self.pending = None
        self.show_reference = True
        self.show_nodes = False
        self.bind("<Configure>", lambda _: self.schedule())
        self.bind("<ButtonPress-1>", self.press)
        self.bind("<ButtonPress-3>", self.press)
        self.bind("<B1-Motion>", self.rotate)
        self.bind("<B3-Motion>", self.translate)
        self.bind("<Button-4>", lambda _: self.magnify(1))
        self.bind("<Button-5>", lambda _: self.magnify(-1))
        self.bind("<MouseWheel>", lambda event: self.magnify(1 if event.delta > 0 else -1))

    def configure_project(self, project, reference):
        self.project = project
        self.reference = reference
        self.states = reference
        beam = project["beam"]
        self.half_depth = max(beam["width_mm"], beam["height_mm"])/2000
        y, z = beam["width_mm"]/2000, beam["height_mm"]/2000
        self.section = np.array(((0,-y,-z),(0,y,-z),(0,y,z),(0,-y,z)))
        n = len(reference)
        u = np.arange(4*(n-1)).reshape(n-1, 4)
        following = np.roll(u, -1, axis=1)
        self.faces = np.vstack((np.stack((u, following, following+4, u+4), axis=-1).reshape(-1, 4),
                                (3, 2, 1, 0), (4*n-4, 4*n-3, 4*n-2, 4*n-1)))
        stripe = ((75, 133, 171), (96, 181, 211), (65, 134, 176), (82, 151, 189))
        self.beam_colors = np.array(list(stripe)*(n-1) + [(177, 194, 209), (240, 176, 86)])
        self.fit()

    def set_states(self, states):
        self.states = states
        self.schedule()

    def fit(self):
        if self.states is not None:
            points = np.concatenate((self.reference[:, :3], self.states[:, :3]))
            self.center = (np.min(points, axis=0) + np.max(points, axis=0))/2
            self.extent = max(1e-8, np.linalg.norm(np.ptp(points, axis=0)) + 2*self.half_depth)
        self.pan[:] = 0
        self.zoom = 1.
        self.schedule()

    def camera(self, view):
        self.yaw, self.pitch = {tr('Isometric'): (-.35, .46), tr('Front XZ'): (0., 0.),
                               tr('Top XY'): (0., math.pi/2), tr('Side YZ'): (math.pi/2, 0.)}[view]
        self.schedule()

    def press(self, event):
        self.anchor = (event.x, event.y)

    def rotate(self, event):
        if self.anchor:
            self.yaw += (event.x-self.anchor[0])*.009
            self.pitch = max(-math.pi/2, min(math.pi/2, self.pitch+(event.y-self.anchor[1])*.009))
            self.press(event)
            self.schedule()

    def translate(self, event):
        if self.anchor:
            self.pan += np.array((event.x, event.y))-self.anchor
            self.press(event)
            self.schedule()

    def magnify(self, direction):
        self.zoom = max(.16, min(18, self.zoom * 1.13**direction))
        self.schedule()

    def schedule(self):
        if self.pending is None:
            self.pending = self.after_idle(self.draw)

    def screen(self, points):
        positions = (points-self.center) @ self.basis
        positions[..., :2] *= (self.scale, -self.scale)
        positions[..., :2] += self.origin
        return positions

    def grid(self):
        step = self.extent/12
        z = min(self.reference[:, 2]) - self.half_depth * 1.4
        cx, cy = self.center[:2]
        limit = 14*step
        for i in range(-14, 15):
            d = i*step
            shade = "#425565" if i % 4 == 0 else "#334351"
            lines = np.array([[(cx+d,cy-limit,z), (cx+d,cy+limit,z)],
                              [(cx-limit,cy+d,z), (cx+limit,cy+d,z)]])
            for line in self.screen(lines):
                self.create_line(*line[:, :2].ravel(), fill=shade)

    def geometry(self):
        vertices = (quat_rotate(self.states[:, None, 3:], self.section)
                    + self.states[:, None, :3]).reshape(-1, 3)
        polygons = self.screen(vertices)[self.faces]
        colors = self.beam_colors
        # Convert depth to screen scale before computing the orientation and light.
        normals = np.cross(polygons[:, 1] - polygons[:, 0], polygons[:, 2] - polygons[:, 0])
        normals[:, 2] /= self.scale
        magnitude = np.linalg.norm(normals, axis=-1)
        visible = (normals[:, 2] < -1e-12) & (magnitude > 1e-12)
        polygons = polygons[visible]
        normals = normals[visible]/magnitude[visible, None]
        lighting = .72 + .4 * np.maximum(0., normals @ np.array((-.22, -.37, -.90)))
        rgb = np.clip(colors[visible] * lighting[:, None], 0, 255).astype(int)
        for index in np.argsort(polygons[..., 2].mean(axis=1)):
            r, g, b = rgb[index]
            self.create_polygon(*polygons[index, :, :2].ravel(), fill=f"#{r:02x}{g:02x}{b:02x}")

    def triad(self, height):
        origin = np.array([47., height-39.])
        for i, label, color in ((0,"X","#f38d86"),(1,"Y","#9fd59c"),(2,"Z","#82baf4")):
            endpoint = origin + self.basis[i, :2]*np.array((21., -21.))
            axis = endpoint-origin
            if np.linalg.norm(axis) < 5:
                endpoint = origin+(-12, 10)
            self.create_line(*origin, *endpoint, fill=color, width=2)
            self.create_text(*(endpoint+np.array((3., -6.))), text=label, fill=color,
                             font=(MONO, 9, "bold"))
        self.create_oval(origin[0]-2, origin[1]-2, origin[0]+2, origin[1]+2, fill="#e6eef7", outline="")

    def draw(self):
        self.pending = None
        self.delete("all")
        if self.states is None:
            return
        w, h = self.winfo_width(), self.winfo_height()
        if min(w, h) < 50:
            return
        right = np.array((math.cos(self.yaw), math.sin(self.yaw), 0.))
        horizontal = np.array((-math.sin(self.yaw), math.cos(self.yaw), 0.))
        up = horizontal*math.sin(self.pitch) + np.array((0., 0., math.cos(self.pitch)))
        self.basis = np.column_stack((right, up, np.cross(right, up)))
        self.origin = np.array((w*.5, h*.50)) + self.pan
        self.scale = min(w*.80, h*1.45)/self.extent*self.zoom
        self.grid()
        ref = self.screen(self.reference[:, :3])
        if self.show_reference and not np.array_equal(self.reference, self.states):
            self.create_line(*ref[:, :2].ravel(), fill="#a0adba", dash=(5, 5), width=1)
        self.geometry()
        points = self.screen(self.states[:, :3])
        if self.show_nodes:
            for x, y in points[:, :2]:
                self.create_oval(x-2, y-2, x+2, y+2, fill="#e5f3fe", outline="#2a3c4d")
        endpoints = ((0, tr('Fixed end'), "#c8d6e3"), (-1, tr('Loaded end'), "#eab578"))
        for index, label, color in endpoints:
            x, y = points[index, :2]
            if 15 < x < w-15 and 32 < y < h-32:
                self.create_oval(x-3, y-3, x+3, y+3, fill=color, outline=VIEW_BG)
                self.create_line(x, y+5, x, y+17, x+8, y+26, fill=color)
                self.create_text(x+11, y+29, text=label, anchor="w", font=(FONT, 9), fill=color)
        self.triad(h)
        length_mm = max(1e-9, 82/self.scale*1000)
        magnitude = 10 ** math.floor(math.log10(length_mm))
        length_mm = max(step*magnitude for step in (1,2,5) if step*magnitude <= length_mm)
        x, y = w-24, h-19
        start = x-length_mm/1000*self.scale
        self.create_line(start, y-4, start, y, x, y, x, y-4, fill="#b2c2d0")
        self.create_text((x+start)/2, y-12, text=f"{length_mm:g} mm", fill=VIEW_FG, font=(MONO, 9))
        self.create_text(17, 16, text=tr('Orthographic'), fill=VIEW_FG, anchor="w", font=(FONT, 9))


class ResultPlot(tk.Canvas):
    def __init__(self, owner, seek):
        super().__init__(owner, background=PLOT_BG, highlightthickness=0, height=155)
        self.seek = seek
        self.rows = None
        self.index = 0
        self.x_column, self.y_column = 0, 4
        self.x_label, self.y_label = tr('Time (s)'), tr('End rotation (°)')
        self.trace = None
        self.pending = None
        self.bind("<Configure>", lambda _: self.schedule())
        self.bind("<Button-1>", self.click)
        self.bind("<B1-Motion>", self.click)

    def schedule(self):
        if self.pending is None:
            self.pending = self.after_idle(self.draw)

    def click(self, event):
        if self.trace is not None:
            nearest = np.argmin(np.sum((self.trace - (event.x, event.y))**2, axis=1))
            self.seek(int(nearest))

    def draw(self):
        self.pending = None
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        a, b = 70, 32
        c, d = w-19, h-32
        self.trace = None
        if c-a < 45 or d-b < 35:
            return
        if self.rows is None or not len(self.rows):
            self.create_text(w/2, h/2-4, text=tr('Run a test or open a result to view the curve'),
                             fill=PLOT_TEXT, font=(FONT, 10))
            return
        x, y = self.rows[:, self.x_column], self.rows[:, self.y_column]
        xt, yt = ticks(float(min(x)), float(max(x)), 5), ticks(float(min(y)), float(max(y)), 3)
        project_x = lambda value: a+(value-xt[0])*(c-a)/(xt[-1]-xt[0])
        project_y = lambda value: d-(value-yt[0])*(d-b)/(yt[-1]-yt[0])
        for value in yt:
            p = project_y(value)
            self.create_line(a, p, c, p, fill=PLOT_GRID)
            self.create_text(a-8, p, text=f"{value:.4g}", anchor="e", fill=PLOT_TEXT, font=(MONO, 8))
        for value in xt:
            p = project_x(value)
            self.create_line(p, b, p, d, fill=PLOT_GRID)
            self.create_text(p, d+9, text=f"{value:.4g}", fill=PLOT_TEXT, font=(MONO, 8))
        self.create_line(a, b, a, d, c, d, fill="#a8bbca")
        self.create_text(a, 13, text=self.y_label, anchor="w", fill=PLOT_TEXT, font=(FONT, 9))
        self.create_text((a+c)/2, h-7, text=self.x_label, fill=PLOT_TEXT, font=(FONT, 8))
        px, py = project_x(x), project_y(y)
        self.trace = np.column_stack((px, py))
        if len(x) > 1:
            points = self.trace
            # Preserve local extrema and sample order when many points fall in one pixel.
            stride = max(1, len(points)//max(1, c-a))
            if stride > 1:
                last = len(points) - len(points)%stride
                blocks = py[:last].reshape(-1, stride)
                starts = np.arange(len(blocks))*stride
                pair = np.column_stack((blocks.argmin(axis=1), blocks.argmax(axis=1)))
                extrema = (np.sort(pair, axis=1) + starts[:, None]).ravel()
                points = points[np.unique(np.r_[0, extrema, np.arange(last, len(points)), len(points)-1])]
            self.create_line(*points.ravel(), fill=TEAL, width=2)
        cursor = min(self.index, len(x)-1)
        cx, cy = self.trace[cursor]
        self.create_line(cx, b, cx, d, fill="#b9813c", dash=(3, 4))
        self.create_oval(cx-3.5, cy-3.5, cx+3.5, cy+3.5, fill="#ac773a", outline="#fff")
