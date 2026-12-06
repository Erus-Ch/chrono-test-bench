"""Embedded Matplotlib charts and per-axis range controls."""
from dataclasses import dataclass
import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager

from .i18n import tr

BACKGROUND = "#ffffff"
TEXT = "#42596e"
GRID = "#e3eaf0"
AXIS = "#a8bbca"
TEAL = "#187289"
PLOT_FONT = ["Noto Sans CJK SC", "DejaVu Sans"] if any(
    font.name == "Noto Sans CJK SC" for font in fontManager.ttflist
) else ["DejaVu Sans"]


@dataclass(frozen=True)
class AxisView:
    scale: str = "linear"
    limits: tuple[float, float] | None = None

    def __post_init__(self):
        if self.scale not in ("linear", "log"):
            raise ValueError(tr("Choose Linear or Log."))
        if self.limits is None:
            return
        lower, upper = self.limits
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError(tr("Enter a finite minimum below the maximum."))
        if self.scale == "log" and lower <= 0:
            raise ValueError(tr("Log limits must be greater than zero."))
        if self.scale == "log":
            width = math.log10(upper) - math.log10(lower)
        else:
            width = upper - lower
        if not math.isfinite(width) or width <= 0:
            raise ValueError(tr("Enter a finite minimum below the maximum."))


def prepare_curve(x, y, scales):
    """Mask both coordinates together, preserving gaps and original sample indices."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    invalid_log = np.zeros(x.shape, dtype=bool)
    if scales[0] == "log":
        invalid_log |= x <= 0
    if scales[1] == "log":
        invalid_log |= y <= 0
    visible = finite & ~invalid_log
    return np.where(visible, x, np.nan), np.where(visible, y, np.nan), int((finite & invalid_log).sum())


class ResponseChart(ttk.Frame):
    def __init__(self, owner, height=180):
        super().__init__(owner)
        self.figure = Figure(figsize=(6, height/100), dpi=100, facecolor=BACKGROUND)
        self.axes = self.figure.add_subplot()
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.widget = self.canvas.get_tk_widget()
        self.widget.configure(highlightthickness=0)
        self.widget.pack(fill="both", expand=True)
        self.canvas.mpl_connect("resize_event", self.resize)
        self.xlabel = self.ylabel = ""
        self.axis_views = {}
        self.defaults = ("linear", "linear")

    def resize(self, _event):
        width, height = self.canvas.get_width_height()
        if width > 1 and height > 1:
            self.figure.subplots_adjust(left=min(.28, 76/width), right=max(.72, 1-17/width),
                                        bottom=min(.34, 42/height), top=max(.65, 1-24/height))

    def axis_keys(self):
        return ("x", self.xlabel, self.defaults[0]), ("y", self.ylabel, self.defaults[1])

    def view_options(self):
        return tuple(self.axis_views.get(key, AxisView(key[-1])) for key in self.axis_keys())

    def edit_axes(self, redraw):
        AxisDialog(self, redraw)

    def render(self, curves, empty_message, extra_label=""):
        """Draw ((x, y, color, dash), ...) on common axes and return the masked samples."""
        views = self.view_options()
        scales = tuple(view.scale for view in views)
        ax = self.axes
        ax.clear()
        self.resize(None)
        for name, scale in zip(("x", "y"), scales):
            setter = getattr(ax, f"set_{name}scale")
            if scale == "log":
                setter("log", nonpositive="mask")
            else:
                setter("linear")

        samples = []
        omitted = 0
        has_data = False
        for raw_x, raw_y, color, dash in curves:
            x, y, hidden = prepare_curve(raw_x, raw_y, scales)
            samples.append((x, y))
            omitted += hidden
            if np.isfinite(x).any():
                has_data = True
                # Small dots retain isolated samples on semilog axes without covering the curve.
                neighbors = np.isfinite(x[:-1]) & np.isfinite(x[1:])
                isolated = np.flatnonzero(np.isfinite(x) & ~np.r_[neighbors, False]
                                          & ~np.r_[False, neighbors])
                line, = ax.plot(x, y, color=color, linewidth=1.3, marker="." if len(isolated) else None,
                                markersize=3.5, markevery=isolated.tolist(), clip_on=True)
                if dash:
                    line.set_dashes(dash)
        if has_data:
            ax.margins(x=.035, y=.075)
            ax.relim()
            ax.autoscale_view()
        notice = empty_message if not curves else tr("No points are positive on the selected log axes.")
        for name, view in zip(("x", "y"), views):
            limits = view.limits
            if limits is None and not has_data and view.scale == "log":
                limits = (1, 10)
            if limits is not None:
                getattr(ax, f"set_{name}lim")(*limits)

        ax.set_xlabel(self.xlabel, fontsize=8.5, color=TEXT, fontfamily=PLOT_FONT)
        ax.text(0, 1.04, self.ylabel, transform=ax.transAxes, ha="left", va="bottom",
                color=TEXT, fontsize=8.5, fontfamily=PLOT_FONT)
        ax.yaxis.set_offset_position("right")
        ax.tick_params(axis="both", colors=TEXT, labelsize=8, direction="out", length=3)
        for name in ("bottom", "left"):
            ax.spines[name].set_color(AXIS)
        for name in ("top", "right"):
            ax.spines[name].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=.7, which="major")
        if not has_data:
            ax.text(.5, .5, notice, transform=ax.transAxes, ha="center", va="center",
                    color=TEXT, fontsize=9, fontfamily=PLOT_FONT)
        else:
            labels = []
            if extra_label:
                labels.append(extra_label)
            if omitted:
                labels.append(tr("Hidden by log scale: {0}").format(omitted))
            if labels:
                ax.text(.985, .96, "  ·  ".join(labels), transform=ax.transAxes, ha="right", va="top",
                        color=TEXT, fontsize=7.5, fontfamily=PLOT_FONT,
                        bbox={"facecolor": BACKGROUND, "edgecolor": "none", "alpha": .88, "pad": 2})
        return samples


class AxisDialog(tk.Toplevel):
    def __init__(self, chart, redraw):
        parent = chart.winfo_toplevel()
        super().__init__(parent)
        self.transient(parent)
        self.title(tr("Chart axes"))
        self.resizable(False, False)
        self.chart = chart
        self.redraw = redraw
        self.keys = chart.axis_keys()
        self.current = chart.axes.get_xlim(), chart.axes.get_ylim()
        self.fields = []
        body = ttk.Frame(self, padding=(14, 10))
        body.pack(fill="both", expand=True)
        for column, caption in enumerate(("Axis", "Scale", "Range", "Minimum", "Maximum")):
            ttk.Label(body, text=tr(caption)).grid(row=0, column=column, sticky="w", padx=4, pady=(0, 5))
        self.names = ("X", "Y")
        for index, (name, label, view) in enumerate(zip(self.names, (chart.xlabel, chart.ylabel), chart.view_options())):
            row = index+1
            ttk.Label(body, text=f"{name} · {label}" if label else name).grid(
                row=row, column=0, sticky="w", padx=4, pady=4)
            scale = ttk.Combobox(body, state="readonly", values=(tr("Linear"), tr("Log")), width=9)
            mode = ttk.Combobox(body, state="readonly", values=(tr("Auto"), tr("Manual")), width=9)
            lower, upper = ttk.Entry(body, width=13), ttk.Entry(body, width=13)
            for column, field in enumerate((scale, mode, lower, upper), 1):
                field.grid(row=row, column=column, sticky="ew", padx=4)
            self.fields.append((scale, mode, lower, upper))
            self.load_row(index, view)
            mode.bind("<<ComboboxSelected>>", lambda _, i=index: self.set_limit_state(i))
        ttk.Label(body, text=tr("Enter limits in the displayed units. Log displays positive values only."),
                  wraplength=540).grid(row=3, column=0, columnspan=5, sticky="w", pady=(9, 3))
        self.error = tk.StringVar()
        ttk.Label(body, textvariable=self.error, foreground="#a24141", wraplength=540).grid(
            row=4, column=0, columnspan=5, sticky="w")
        buttons = ttk.Frame(body)
        buttons.grid(row=5, column=0, columnspan=5, sticky="ew", pady=(6, 0))
        ttk.Button(buttons, text=tr("Reset axes"), command=self.reset).pack(side="left")
        apply_button = ttk.Button(buttons, text=tr("Apply"), style="Accent.TButton", command=self.apply)
        apply_button.pack(side="right")
        ttk.Button(buttons, text=tr("Cancel"), command=self.destroy).pack(side="right", padx=5)
        self.bind("<Escape>", lambda _: self.destroy())
        self.bind("<Return>", lambda _: self.apply())
        self.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width()-self.winfo_reqwidth())//2
        y = parent.winfo_rooty() + (parent.winfo_height()-self.winfo_reqheight())//2
        self.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.grab_set()
        apply_button.focus_set()

    def set_limit_state(self, index):
        _, mode, lower, upper = self.fields[index]
        state = "disabled" if mode.current() == 0 else "normal"
        for entry in (lower, upper):
            entry.configure(state=state)

    def load_row(self, index, view):
        scale, mode, lower, upper = self.fields[index]
        scale.current(1 if view.scale == "log" else 0)
        mode.current(0 if view.limits is None else 1)
        for entry, value in zip((lower, upper), view.limits or self.current[index]):
            entry.configure(state="normal")
            entry.delete(0, "end")
            entry.insert(0, f"{value:.15g}")
        self.set_limit_state(index)

    def reset(self):
        for index, default in enumerate(self.chart.defaults):
            self.load_row(index, AxisView(default))
        self.error.set("")

    def apply(self):
        views = []
        for index, (scale, mode, lower, upper) in enumerate(self.fields):
            bounds = None
            if mode.current() == 1:
                try:
                    bounds = float(lower.get()), float(upper.get())
                except ValueError:
                    self.error.set(f"{self.names[index]} · {tr('Enter numeric limits.')}")
                    return
            try:
                views.append(AxisView("log" if scale.current() == 1 else "linear", bounds))
            except ValueError as error:
                self.error.set(f"{self.names[index]} · {error}")
                return
        self.chart.axis_views.update(zip(self.keys, views))
        self.destroy()
        self.redraw()
