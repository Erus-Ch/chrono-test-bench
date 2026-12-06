"""Native canvas views for 3-D specimen geometry and sampled results."""
import math

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.lines import Line2D
from matplotlib.transforms import IdentityTransform
from PIL import Image, ImageTk
import tkinter as tk

import numpy as np

from .i18n import tr
from .project import quat_rotate

from .plotting import ResponseChart, TEAL

LIGHT = np.array((-.32, .41, .854))
TRIANGLES = np.array(((0, 1, 2), (0, 2, 3)))

VIEW_BG = "#202b38"
VIEW_FG = "#c6d6e3"
FONT = "Noto Sans CJK SC"
MONO = "DejaVu Sans Mono"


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
        self.mesh_renderer = self.mesh_image = None
        self.render_size = ()
        self.transform = IdentityTransform()
        self.apple = self.tk.call("tk", "windowingsystem") == "aqua"
        self.bind("<Configure>", lambda _: self.schedule())
        self.bind("<ButtonPress-1>", self.press)
        self.bind("<ButtonPress-3>", self.press)
        self.bind("<B1-Motion>", self.rotate)
        self.bind("<B3-Motion>", self.translate)
        if self.apple:
            self.bind("<ButtonPress-2>", self.press)
            self.bind("<B2-Motion>", self.translate)
            self.bind("<Control-ButtonPress-1>", self.press)
            self.bind("<Control-B1-Motion>", self.translate)
        self.bind("<Button-4>", lambda _: self.magnify(1))
        self.bind("<Button-5>", lambda _: self.magnify(-1))
        self.bind("<MouseWheel>", self.wheel)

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

    def wheel(self, event):
        units = 12 if self.apple else 120
        self.magnify(max(-3., min(3., event.delta/units)))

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

    def geometry(self, width, height):
        vertices = (quat_rotate(self.states[:, None, 3:], self.section)
                    + self.states[:, None, :3]).reshape(-1, 3)
        polygons = self.screen(vertices)[self.faces]
        normals = np.cross(polygons[:, 1]-polygons[:, 0], polygons[:, 2]-polygons[:, 0])
        normals[:, 2] /= self.scale
        magnitude = np.maximum(1e-30, np.linalg.norm(normals, axis=1))
        lighting = .66 + .48 * np.maximum(0, (normals @ (-LIGHT[0], LIGHT[1], -LIGHT[2]))/magnitude)
        colors = np.broadcast_to((self.beam_colors * (lighting[:, None]/255))[:, None, :],
                                 (len(polygons), 4, 3))

        corners = polygons[..., :2]
        first, second = corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]
        area = first[:, 0]*second[:, 1]-first[:, 1]*second[:, 0]
        visible = np.flatnonzero((area < -1e-9)
                                 & ~np.all(corners[..., 0] < 0, axis=1)
                                 & ~np.all(corners[..., 0] > width, axis=1)
                                 & ~np.all(corners[..., 1] < 0, axis=1)
                                 & ~np.all(corners[..., 1] > height, axis=1))
        if not len(visible):
            return
        ordered = visible[np.argsort(polygons[visible, :, 2].mean(axis=1))]
        xy = corners[ordered][:, TRIANGLES].reshape(-1, 3, 2)
        rgba = np.ones((*xy.shape[:2], 4))
        rgba[..., :3] = np.clip(colors[ordered][:, TRIANGLES].reshape(-1, 3, 3), 0, 1)

        # Work only on the viewport region occupied by the mesh. Align the bounds
        # so small movements can reuse the native raster buffer.
        left, top = np.maximum(0, np.floor((xy.min(axis=(0, 1))-2)/32)*32).astype(int)
        right, bottom = np.minimum((width, height), np.ceil((xy.max(axis=(0, 1))+2)/32)*32).astype(int)
        if right <= left or bottom <= top:
            return
        size = int(right-left), int(bottom-top)
        if size != self.render_size:
            self.mesh_renderer = RendererAgg(*size, dpi=100)
            self.mesh_image = None
            self.render_size = size
        renderer = self.mesh_renderer
        renderer.clear()
        xy[..., 0] -= left
        xy[..., 1] = bottom-xy[..., 1]
        renderer.draw_gouraud_triangles(renderer.new_gc(), xy, rgba, self.transform)
        image = Image.frombuffer("RGBA", size, renderer.buffer_rgba(), "raw", "RGBA", 0, 1)
        if self.mesh_image is None:
            self.mesh_image = ImageTk.PhotoImage(image, master=self)
        else:
            self.mesh_image.paste(image)
        self.create_image(int(left), int(top), image=self.mesh_image, anchor="nw")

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
        self.geometry(w, h)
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


class ResultPlot(ResponseChart):
    def __init__(self, owner, seek):
        super().__init__(owner, height=176)
        self.seek = seek
        self.rows = None
        self.index = 0
        self.x_column, self.y_column = 0, 4
        self.x_label, self.y_label = tr("Time (s)"), tr("End rotation (°)")
        self.trace = None
        self.pending = None
        self.rendered_rows = None
        self.rendered_config = None
        self.background = None
        self.cursor = None
        self.pick_indices = np.empty(0, dtype=int)
        self.pick_pixels = np.empty((0, 2))
        self.canvas.mpl_connect("button_press_event", self.click)
        self.canvas.mpl_connect("motion_notify_event", self.drag)
        self.canvas.mpl_connect("draw_event", self.remember_background)

    def schedule(self):
        if self.pending is None:
            self.pending = self.after_idle(self.draw)

    def drag(self, event):
        if event.button == 1:
            self.click(event)

    def click(self, event):
        if event.inaxes is not self.axes or event.button != 1 or not len(self.pick_indices):
            return
        delta = self.pick_pixels-(event.x, event.y)
        nearest = np.argmin(np.einsum("ij,ij->i", delta, delta))
        self.seek(int(self.pick_indices[nearest]))

    def data_for_plot(self):
        return self.rows[:, self.x_column], self.rows[:, self.y_column]

    def draw(self):
        self.pending = None
        self.xlabel, self.ylabel = self.x_label, self.y_label
        settings = (self.x_column, self.y_column,
                    self.xlabel, self.ylabel, self.view_options())
        if self.rendered_rows is self.rows and self.rendered_config == settings and self.background is not None:
            if self.cursor is not None:
                self.canvas.restore_region(self.background)
                self.draw_cursor()
                self.canvas.blit(self.axes.bbox)
            return
        self.rendered_rows, self.rendered_config = self.rows, settings
        self.trace = None
        self.cursor = None
        self.background = None
        curves = []
        if self.rows is not None and len(self.rows):
            x, y = self.data_for_plot()
            curves.append((x, y, TEAL, ()))
        samples = self.render(curves, tr("Run a test or open a result to view the curve"))
        if samples:
            self.trace = x, y = samples[0]
            line = Line2D([], [], color="#b9813c", linewidth=1., linestyle="--",
                          transform=self.axes.get_xaxis_transform(), animated=True)
            point = Line2D([], [], marker="o", color="#ac773a", markeredgecolor="white",
                           markersize=5.5, animated=True)
            for artist in (line, point):
                self.axes.add_artist(artist)
            self.cursor = line, point
        self.canvas.draw()

    def remember_background(self, _event):
        self.background = self.canvas.copy_from_bbox(self.axes.bbox)
        self.pick_indices = np.empty(0, dtype=int)
        if self.trace is not None:
            x, y = self.trace
            left, right = self.axes.get_xlim()
            bottom, top = self.axes.get_ylim()
            self.pick_indices = np.flatnonzero((x >= left) & (x <= right) & (y >= bottom) & (y <= top))
            self.pick_pixels = self.axes.transData.transform(np.column_stack(
                (x[self.pick_indices], y[self.pick_indices])))
        self.draw_cursor()

    def draw_cursor(self):
        if self.cursor is None:
            return
        x, y = self.trace
        index = min(self.index, len(x)-1)
        cx, cy = x[index], y[index]
        left, right = self.axes.get_xlim()
        bottom, top = self.axes.get_ylim()
        if left <= cx <= right and bottom <= cy <= top:
            line, point = self.cursor
            line.set_data((cx, cx), (0, 1))
            point.set_data((cx,), (cy,))
            self.axes.draw_artist(line)
            self.axes.draw_artist(point)
