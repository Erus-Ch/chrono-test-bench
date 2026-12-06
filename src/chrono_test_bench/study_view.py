"""Native editor and results view for parameter and refinement studies."""
from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .batch import (AXES, DEFAULT_GRID, HAS_RESULTS, MANIFEST, MESH, STEP, BatchRunner, case_label,
                    convergence_reference, convergence_rows, create_study, load_study, make_study,
                    metric_value, result_path, values_from_text)
from .i18n import tr
from .project import COMMAND_UNITS, CONTROLS, METRICS, available_cpus, load_results, read_results
from .views import FONT, MONO, PLOT_BG, PLOT_GRID, PLOT_TEXT, ticks

COLORS = ("#206e9d", "#a85b15", "#48825e", "#925084", "#2c8390",
          "#a84452", "#405cac", "#7a6839", "#252e40")
DASHES = ((7, 3), (3, 3), ())


def format_value(value, digits=8):
    return "—" if value is None else f"{value:.{digits}g}"


class OverlayPlot(tk.Canvas):
    def __init__(self, owner):
        super().__init__(owner, bg=PLOT_BG, highlightthickness=0)
        self.curves = []
        self.xlabel = self.ylabel = ""
        self.empty_message = tr("Select completed cases to overlay their responses.")
        self.bind("<Configure>", lambda _: self.draw())

    def draw(self):
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        left, right, top, bottom = 85, width-24, 27, height-38
        if right-left < 50 or bottom-top < 40:
            return
        if not self.curves:
            self.create_text(width/2, height/2, text=self.empty_message, fill=PLOT_TEXT, font=(FONT, 10))
            return
        axis_ticks = []
        for axis, count in ((0, 6), (1, 4)):
            minimum = min(np.min(curve[axis]) for curve in self.curves)
            maximum = max(np.max(curve[axis]) for curve in self.curves)
            scale = max(abs(minimum), abs(maximum))
            # A perfectly flat trace still needs meaningful tick spacing.
            if maximum-minimum <= max(1e-14, scale*1e-12):
                padding = max(1e-12, .05*scale)
                minimum, maximum = minimum-padding, maximum+padding
            axis_ticks.append(ticks(minimum, maximum, count))
        xticks, yticks = axis_ticks

        def xpixel(value):
            return left+(value-xticks[0])*(right-left)/(xticks[-1]-xticks[0])

        def ypixel(value):
            return bottom-(value-yticks[0])*(bottom-top)/(yticks[-1]-yticks[0])

        for value in xticks:
            x = xpixel(value)
            self.create_line(x, top, x, bottom, fill=PLOT_GRID)
            self.create_text(x, bottom+12, text=f"{value:.4g}", fill=PLOT_TEXT, font=(MONO, 8))
        for value in yticks:
            y = ypixel(value)
            self.create_line(left, y, right, y, fill=PLOT_GRID)
            self.create_text(left-8, y, text=f"{value:.4g}", anchor="e", fill=PLOT_TEXT, font=(MONO, 8))
        self.create_line(left, top, left, bottom, right, bottom, fill="#a8bbca")
        for x, y, color, dash in self.curves:
            if len(x) > 1:
                stride = max(1, len(x)//max(1, right-left))
                if stride > 1:
                    end = len(y) - len(y)%stride
                    blocks = y[:end].reshape(-1, stride)
                    starts = np.arange(len(blocks))*stride
                    extremes = starts[:, None] + np.column_stack((blocks.argmin(axis=1), blocks.argmax(axis=1)))
                    indices = np.unique(np.r_[0, extremes.ravel(), np.arange(end, len(y)), len(y)-1])
                    x, y = x[indices], y[indices]
                self.create_line(*np.column_stack((xpixel(x), ypixel(y))).ravel(),
                                 fill=color, dash=dash, width=2)
            else:
                u, v = xpixel(x[0]), ypixel(y[0])
                self.create_oval(u-2, v-2, u+2, v+2, fill=color, outline="")
        self.create_text(left, 11, text=self.ylabel, anchor="w", fill=PLOT_TEXT, font=(FONT, 9))
        self.create_text((left+right)/2, height-9, text=self.xlabel, fill=PLOT_TEXT, font=(FONT, 9))


class StudyWindow(tk.Toplevel):
    def __init__(self, workbench, project, convergence=False, directory=None):
        super().__init__(workbench.root)
        self.workbench = workbench
        self.project = project
        self.directory = Path(directory) if directory else None
        self.study = load_study(self.directory) if self.directory else None
        if self.study:
            self.project = self.study["project"]
            convergence = self.study["kind"] == "convergence"
        self.runner = None
        self.timer = None
        self.cache = {}
        self.swatches = []
        self.title(tr("Parameter study"))
        self.geometry(f"1110x{max(680, min(810, self.winfo_screenheight()-85))}")
        self.minsize(960, 680)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.mode = tk.StringVar(value=tr("Convergence") if convergence else tr("Parameter sweep"))
        self.budget = tk.IntVar(value=self.study["cpu_budget"] if self.study else
                                min(available_cpus(), 2*int(project["solver"]["cpu_threads"])))
        self.status = tk.StringVar(value=tr("Ready"))
        self.detail = tk.StringVar()
        self.location = tk.StringVar()
        self.axes = {key: tr(value) for key, value in AXES.items()}
        target = self.project["test"]
        _, unit = CONTROLS[target["mode"]][target["control"]]
        self.axes["test.target"] = f"{tr('Load target')} ({unit})"
        self.method = tk.StringVar(value=tr("Response"))
        self.horizontal = {0: tr("Time"), 1: tr("Command"), 2: tr("Axial displacement"),
                           3: tr("Transverse displacement"), 4: tr("End rotation")}
        default_metric = {"stretch": "Axial displacement", "twist": "End rotation",
                          "bend": "Transverse displacement"}
        self.measure = tk.StringVar(value=tr(default_metric[target["mode"]]))
        self.series = tk.StringVar(value=tr("Final value"))
        self.build()
        if self.study:
            self.load_settings()
        else:
            self.change_mode()
        self.refresh()
        self.show_all()

    def build(self):
        settings = ttk.Frame(self, padding=(13, 9))
        settings.pack(fill="x")
        for col, weight in ((1, 1), (3, 1)):
            settings.columnconfigure(col, weight=weight)
        ttk.Label(settings, text=tr("Study type")).grid(row=0, column=0, sticky="w", padx=(0, 7))
        selector = ttk.Combobox(settings, textvariable=self.mode, state="readonly", width=20,
                                values=(tr("Parameter sweep"), tr("Convergence")))
        selector.grid(row=0, column=1, sticky="w", padx=(0, 10), pady=3)
        selector.bind("<<ComboboxSelected>>", self.change_mode)
        ttk.Label(settings, text=tr("CPU budget")).grid(row=0, column=2, sticky="w", padx=(0, 7))
        budget = ttk.Spinbox(settings, textvariable=self.budget, from_=1, to=available_cpus(), width=6)
        budget.grid(row=0, column=3, sticky="w")
        threads = int(self.project["solver"]["cpu_threads"])
        ttk.Label(settings, text=tr("{0} thread(s) per case").format(threads)).grid(row=0, column=4, sticky="w", padx=6)

        none = tr("No second parameter")
        self.axis_a = ttk.Combobox(settings, state="readonly", values=list(self.axes.values()), width=23)
        self.axis_b = ttk.Combobox(settings, state="readonly", values=[none, *self.axes.values()], width=23)
        self.axis_a.grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 2))
        self.axis_b.grid(row=2, column=0, columnspan=2, sticky="w", pady=2)
        self.values_a = ttk.Entry(settings, width=29)
        self.values_b = ttk.Entry(settings, width=29)
        self.values_a.grid(row=1, column=2, columnspan=2, sticky="ew", padx=(0, 9))
        self.values_b.grid(row=2, column=2, columnspan=2, sticky="ew", padx=(0, 9))
        self.locked_widgets = (selector, budget, self.axis_a, self.axis_b, self.values_a, self.values_b)
        self.axis_b.bind("<<ComboboxSelected>>", self.second_axis)

        actions = ttk.Frame(settings)
        actions.grid(row=1, column=4, rowspan=2, sticky="ew")
        self.run_button = ttk.Button(actions, text=tr("Run study"), style="Accent.TButton", command=self.start)
        self.stop_button = ttk.Button(actions, text=tr("Stop after active cases"), command=self.stop)
        self.retry_button = ttk.Button(actions, text=tr("Resume / Retry"), command=lambda: self.start(retry=True))
        for item in (self.run_button, self.stop_button, self.retry_button):
            item.pack(side="left", padx=(0, 4))
        ttk.Label(settings, textvariable=self.location, anchor="w").grid(row=3, column=0, columnspan=5,
                                                                        sticky="ew", pady=(5, 0))

        footer = ttk.Frame(self, padding=(10, 6))
        footer.pack(side="bottom", fill="x")
        ttk.Label(footer, textvariable=self.status).pack(side="left")
        self.progress = ttk.Progressbar(footer, length=135)
        self.progress.pack(side="right")

        panels = ttk.Panedwindow(self, orient="vertical")
        panels.pack(fill="both", expand=True, padx=10)
        chart = ttk.Frame(panels)
        data = ttk.Frame(panels)
        panels.add(chart, weight=3)
        panels.add(data, weight=2)
        chart_options = ttk.Frame(chart, padding=(2, 4))
        chart_options.pack(fill="x")
        self.x_axis = ttk.Combobox(chart_options, state="readonly", values=list(self.horizontal.values()), width=19)
        self.x_axis.current(0)
        self.x_axis.pack(side="left", padx=(0, 4))
        y = ttk.Combobox(chart_options, state="readonly", textvariable=self.measure, width=24,
                        values=[tr(name) for name, _ in METRICS.values()])
        y.pack(side="left", padx=4)
        self.plot_mode = ttk.Combobox(chart_options, textvariable=self.method, state="readonly", width=25,
                                      values=(tr("Response"), tr("Difference from finest")))
        self.plot_mode.pack(side="left", padx=4)
        for menu in (self.x_axis, y, self.plot_mode):
            menu.bind("<<ComboboxSelected>>", self.chart_changed)
        ttk.Button(chart_options, text=tr("Show all curves"), command=self.show_all).pack(side="right")
        self.plot = OverlayPlot(chart)
        self.plot.pack(fill="both", expand=True)

        table_options = ttk.Frame(data, padding=(1, 5))
        table_options.pack(fill="x")
        statistic = ttk.Combobox(table_options, state="readonly", textvariable=self.series, width=21,
                                  values=(tr("Final value"), tr("Sampled peak |value|")))
        statistic.pack(side="left")
        statistic.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Label(table_options, textvariable=self.detail).pack(side="left", padx=10)
        ttk.Button(table_options, text=tr("Open selected case"), command=self.open_case).pack(side="right")
        frame = ttk.Frame(data)
        frame.pack(fill="both", expand=True)
        columns = ("values", "state", "value", "ref", "mesh", "step", "wall")
        self.table = ttk.Treeview(frame, columns=columns, show="tree headings", selectmode="extended", height=10)
        self.table.heading("#0", text=tr("Case"))
        self.table.column("#0", width=112, stretch=False)
        for key, title, width in zip(columns,
               ("Parameters", "Status", "Value", "Finest Δ %", "Mesh Δ %", "Step Δ %", "Wall (s)"),
               (220, 118, 92, 82, 82, 82, 68)):
            self.table.heading(key, text=tr(title))
            self.table.column(key, width=width, minwidth=60, stretch=key == "values",
                               anchor="w" if key in ("values", "state") else "e")
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        scrollbar.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.bind("<<TreeviewSelect>>", lambda _: self.refresh_plot())
        self.table.bind("<Double-1>", lambda _: self.open_case())

    def change_mode(self, _event=None):
        convergence = self.mode.get() == tr("Convergence")
        self.axis_a.set(self.axes[MESH] if convergence else self.axes["test.target"])
        self.axis_b.set(self.axes[STEP] if convergence else tr("No second parameter"))
        target = self.project["test"]["target"]
        defaults = list(DEFAULT_GRID.values()) if convergence else [[target, target*1.5] if target else [0, 1], []]
        for widget, values in zip((self.values_a, self.values_b), defaults):
            widget.configure(state="normal")
            widget.delete(0, "end")
            widget.insert(0, ", ".join(f"{v:g}" for v in values))
        self.axis_a.configure(state="disabled" if convergence else "readonly")
        self.axis_b.configure(state="disabled" if convergence else "readonly")
        self.second_axis()
        self.sync_plot_options(convergence)

    def second_axis(self, _event=None):
        self.values_b.configure(state="disabled" if self.axis_b.get() == tr("No second parameter") else "normal")

    def sync_plot_options(self, convergence):
        self.plot_mode.configure(state="readonly" if convergence else "disabled")
        if not convergence:
            self.method.set(tr("Response"))

    def load_settings(self):
        axes = iter(self.study["axes"].items())
        for selector, field in ((self.axis_a, self.values_a), (self.axis_b, self.values_b)):
            axis, values = next(axes, (None, []))
            selector.set(self.axes.get(axis, tr("No second parameter")))
            field.insert(0, ", ".join(f"{v:g}" for v in values))
        for widget in self.locked_widgets:
            widget.configure(state="disabled")
        self.sync_plot_options(self.study["kind"] == "convergence")

    def start(self, retry=False):
        if self.runner:
            return
        if self.workbench.process:
            self.status.set(tr("Finish the single run before starting a study."))
            return
        created = False
        try:
            if self.directory is None:
                axes = {}
                for selector, values in ((self.axis_a, self.values_a), (self.axis_b, self.values_b)):
                    key = next((key for key, name in self.axes.items() if name == selector.get()), None)
                    if key is not None:
                        if key in axes:
                            raise ValueError(tr("Choose two different sweep parameters."))
                        axes[key] = values_from_text(values.get())
                budget = self.budget.get()
                if budget > available_cpus():
                    raise ValueError(tr("The CPU budget exceeds the available logical CPUs."))
                plan = make_study(self.project, axes, budget, self.mode.get() == tr("Convergence"))
                parent = filedialog.askdirectory(parent=self, title=tr("Choose the folder for study results"))
                if not parent:
                    return
                directory = Path(tempfile.mkdtemp(prefix="chrono-study-", dir=parent))
                create_study(directory, plan)
                self.directory = directory
                created = True
            self.runner = BatchRunner(self.directory, retry=retry)
            self.study = self.runner.study
            if created:
                for widget in self.locked_widgets:
                    widget.configure(state="disabled")
            self.cache.clear()
            self.poll()
        except (OSError, tk.TclError, ValueError) as error:
            messagebox.showerror(tr("Cannot run study"), str(error), parent=self)

    def poll(self):
        self.timer = None
        if self.runner is None:
            return
        try:
            self.runner.tick()
            done = self.runner.done
            if done:
                self.runner.close()
                self.runner = None
            self.refresh()
            if done:
                self.show_all()
            else:
                self.timer = self.after(180, self.poll)
        except (OSError, ValueError) as error:
            runner, self.runner = self.runner, None
            if runner:
                try:
                    runner.close()
                except OSError:
                    pass
            self.refresh()
            messagebox.showerror(tr("Study interrupted"), str(error), parent=self)

    def stop(self):
        if self.runner:
            try:
                self.runner.stop_after_active()
                self.refresh()
            except OSError as error:
                messagebox.showerror(tr("Cannot stop study"), str(error), parent=self)

    def column(self):
        return next(index for index, (label, _) in METRICS.items() if tr(label) == self.measure.get())

    def refresh(self):
        running = self.runner is not None
        cases = self.study["cases"] if self.study else []
        retry = any(case["state"] != "Completed" for case in cases)
        self.run_button.configure(state="disabled" if self.study or running else "normal")
        self.stop_button.configure(state="normal" if running and not self.runner.stopping else "disabled")
        self.retry_button.configure(state="normal" if retry and not running else "disabled")
        if not self.study:
            return
        self.location.set(str(self.directory))
        counts = {state: sum(case["state"] == state for case in cases)
                  for state in ("Queued", "Running", "Completed", "Warning", "Failed", "Cancelled")}
        self.status.set("  ·  ".join(f"{tr(state)} {count}" for state, count in counts.items() if count))
        self.progress.configure(maximum=len(cases), value=len(cases)-counts["Queued"]-counts["Running"])
        column = self.column()
        label, unit = METRICS[column]
        self.table.heading("value", text=f"{tr('Value')} ({unit})")
        statistic = "final" if self.series.get() == tr("Final value") else "peak"
        comps = {row[0]["id"]: row for row in convergence_rows(self.study, column, statistic)}
        ref = convergence_reference(self.study)
        detail = tr("Finest case: {0}").format(case_label(self.study, ref)) if ref else tr("Select cases to compare curves")
        self.detail.set(detail)
        for index, case in enumerate(cases):
            key = case["id"]
            state = case["state"]
            row = comps.get(key)
            measured = metric_value(case, column, statistic)
            stats = tuple(format_value(row[pos][1], 3) for pos in (3, 5, 7)) if row else ("—",)*3
            values = (case_label(self.study, case), tr(state), format_value(measured), *stats,
                      f"{case['wall_s']:.2f}" if "wall_s" in case else "—")
            tag = f"curve-{index}"
            self.table.tag_configure(tag, foreground=COLORS[index % len(COLORS)] if state in HAS_RESULTS else "#617789")
            if self.table.exists(key):
                self.table.item(key, values=values, tags=(tag,))
            else:
                swatch = tk.PhotoImage(master=self, width=13, height=10)
                swatch.put(COLORS[index % len(COLORS)], to=(1, 3, 12, 7))
                self.swatches.append(swatch)
                self.table.insert("", "end", iid=key, text=key, image=swatch, values=values, tags=(tag,))
        self.refresh_plot()

    def show_all(self):
        if self.study:
            self.table.selection_set([case["id"] for case in self.study["cases"] if case["state"] in HAS_RESULTS])
            self.refresh_plot()

    def chart_changed(self, _event=None):
        if self.method.get() == tr("Difference from finest"):
            self.x_axis.current(0)
            self.x_axis.configure(state="disabled")
        else:
            self.x_axis.configure(state="readonly")
        self.refresh()

    def curve(self, case):
        key = case["id"]
        if key not in self.cache:
            self.cache[key] = read_results(result_path(self.directory, case), include_poses=False)[1]
        return self.cache[key]

    def refresh_plot(self):
        self.plot.curves = []
        self.plot.empty_message = tr("Select completed cases to overlay their responses.")
        if self.study is None:
            self.plot.draw()
            return
        column = self.column()
        label, unit = METRICS[column]
        x = self.x_axis.current()
        xlabels = (("Time", "s"), ("Command", COMMAND_UNITS[self.project["test"]["control"]]),
                   METRICS[2], METRICS[3], METRICS[4])
        x_label, x_unit = xlabels[x]
        self.plot.xlabel = f"{tr(x_label)} ({x_unit})"
        difference = self.method.get() == tr("Difference from finest")
        self.plot.ylabel = f"{'Δ ' if difference else ''}{tr(label)} ({unit})"
        chosen = set(self.table.selection())
        reference = convergence_reference(self.study)
        try:
            if difference and reference["state"] != "Completed":
                self.plot.empty_message = tr("The finest case must complete before plotting differences.")
            else:
                ref = self.curve(reference) if difference else None
                for index, case in enumerate(self.study["cases"]):
                    if case["id"] not in chosen or case["state"] not in HAS_RESULTS:
                        continue
                    data = self.curve(case)
                    if column >= data.shape[1]:
                        continue
                    if ref is not None:
                        overlap = data[:, 0] <= ref[-1, 0]+1e-12
                        times = data[overlap, 0]
                        delta = data[overlap, column] - np.interp(times, ref[:, 0], ref[:, column])
                    else:
                        times, delta = data[:, x], data[:, column]
                    if len(delta):
                        self.plot.curves.append((times, delta, COLORS[index % len(COLORS)], DASHES[index % 3]))
        except (OSError, ValueError) as error:
            self.plot.curves = []
            self.plot.empty_message = str(error)
        self.plot.draw()
        if len(chosen) == 1:
            case = next(case for case in self.study["cases"] if case["id"] in chosen)
            if case.get("error"):
                self.detail.set(case["error"][:120])
            elif case.get("solver_status") and case["state"] == "Warning":
                self.detail.set(case["solver_status"][:120])

    def open_case(self):
        selected = self.table.selection()
        if len(selected) != 1:
            return
        case = next(case for case in self.study["cases"] if case["id"] == selected[0])
        if case["state"] not in HAS_RESULTS or not self.workbench.allow_switch():
            return
        path = result_path(self.directory, case)
        try:
            self.workbench.set_result(load_results(path), path)
            self.workbench.root.lift()
        except (OSError, ValueError) as error:
            messagebox.showerror(tr("Cannot open file"), str(error), parent=self)

    def close(self):
        if self.runner:
            self.stop()
            self.status.set(tr("Active cases will finish before this study can close."))
            return
        if self.timer is not None:
            self.after_cancel(self.timer)
        self.workbench.study_window = None
        self.destroy()
