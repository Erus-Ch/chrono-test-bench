"""Project Chrono's native desktop workbench for specimen loading."""
from collections import deque
import copy
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .batch import MANIFEST, beam_example, load_study
from .program_example import cycle_example
from .i18n import set_language, tr
from .project import (AXES, CONTROLS, METRICS, MODES, Results, atomic_write, available_cpus,
                      default_project, default_test, export_csv, initial_pose, load_project,
                      load_results, save_project, save_results, validate_project)
from .project import run_duration
from .program import program_schedule, result_stage
from .program_view import ProgramEditor
from .views import FONT, MONO, ResultPlot, SpecimenView
from .study_view import StudyWindow

BG, PANEL, FIELD = "#edf2f6", "#f7f9fb", "#ffffff"
BORDER, INK, MUTED = "#d3dfe8", "#24394c", "#617789"
ACTIVE, LINK = "#d9eaf2", "#165e82"
INTEGRATORS = {"implicit_euler": 'Linearized implicit Euler', "hht": 'HHT (automatic substeps)'}
AXIAL = {"fixed": 'Fixed initial span', "force": 'Axial force control'}
TARGETS = {"stretch": {"displacement": .6, "force": 30.},
           "twist": {"angle": 24., "moment": .4},
           "bend": {"angle": 25., "moment": .6, "force": .5}}
LANGUAGES = {"en": "English", "zh_CN": "简体中文"}


class Workbench:
    def __init__(self, root, path=None):
        self.root = root
        default_config = Path.home()/("Library/Application Support" if sys.platform == "darwin" else ".config")
        config_home = Path(os.environ.get("XDG_CONFIG_HOME") or default_config)
        self.preferences_path = config_home / "chrono-test-bench" / "preferences.json"
        self.language, self.default_threads = self.read_preferences()
        set_language(self.language)
        self.project = default_project(cpu_threads=self.default_threads)
        self.path = None
        self.dirty = False
        self.context = {}
        self.fields = {}
        self.bound_widgets = []
        self.process = None
        self.study_window = None
        self.paused = False
        self.stopping = False
        self.status = ""
        self.messages = queue.Queue()
        self.diagnostics = deque(maxlen=50)
        self.live_rows, self.live_poses, self.live_stages = [], [], []
        self.data = None
        self.index = 0
        self.playing = False
        self.play_started = 0.
        self.play_origin = 0.
        self.replay_times = []
        self.drag_sync = False
        self.build()
        self.set_project(self.project)
        if path:
            try:
                path = Path(path).expanduser().resolve()
                if path.name == MANIFEST or path.is_dir():
                    self.open_study_path(path)
                elif path.suffix.lower() == ".npz":
                    self.set_result(load_results(path), path)
                else:
                    self.set_project(load_project(path), path)
            except (ValueError, OSError) as error:
                self.alert(tr('Cannot open file'), error)
        self.poll_timer = self.root.after(30, self.poll)
        self.root.bind("<Destroy>", self.cancel_poll, add="+")

    def cancel_poll(self, event):
        if event.widget is self.root and self.poll_timer is not None:
            self.root.after_cancel(self.poll_timer)
            self.poll_timer = None

    def read_preferences(self):
        try:
            preferences = json.loads(self.preferences_path.read_text(encoding="utf-8"))
            language = preferences.get("language", "en")
            threads = preferences.get("cpu_threads", 1)
        except (AttributeError, OSError, ValueError):
            return "en", 1
        if not isinstance(language, str) or language not in LANGUAGES:
            language = "en"
        if type(threads) is not int or not 1 <= threads <= available_cpus():
            threads = 1
        return language, threads

    def settings_dialog(self):
        if self.study_window:
            if self.study_window.runner:
                self.status_text.set(tr("Finish the active study before changing settings."))
                self.study_window.lift()
                return
            self.study_window.close()
        if self.process:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(tr('Settings'))
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.configure(bg=PANEL)
        content = tk.Frame(dialog, bg=PANEL, padx=15, pady=12)
        content.pack(fill="both", expand=True)
        language = tk.StringVar(value=LANGUAGES[self.language])
        threads = tk.StringVar(value=self.fields[("solver", "cpu_threads")][0].get())
        self.label(content, tr('Interface language'), anchor="w").grid(row=0, column=0, sticky="w", pady=5)
        ttk.Combobox(content, state="readonly", textvariable=language,
                     values=list(LANGUAGES.values()), width=15).grid(row=0, column=1, sticky="ew", pady=5)
        self.label(content, tr('CPU threads'), anchor="w").grid(row=1, column=0, sticky="w", pady=5, padx=(0, 17))
        spinbox = ttk.Spinbox(content, from_=1, to=available_cpus(),
                              textvariable=threads, width=15)
        spinbox.grid(row=1, column=1, sticky="ew", pady=5)
        message = tr('Available on this computer: {0} logical CPUs. Changes apply to the next run.')
        self.label(content, message.format(available_cpus()), fg=MUTED, size=9,
                   wraplength=365, justify="left", anchor="w").grid(
                       row=2, column=0, columnspan=2, sticky="w", pady=(3, 9))
        error_message = tk.StringVar()
        self.label(content, variable=error_message, fg="#9d3641", size=9, wraplength=365,
                   justify="left", anchor="w").grid(row=3, column=0, columnspan=2, sticky="w")
        buttons = tk.Frame(content, bg=PANEL)
        buttons.grid(row=4, column=0, columnspan=2, sticky="e", pady=(8, 0))

        def apply():
            try:
                count = int(threads.get())
                if not 1 <= count <= available_cpus():
                    raise ValueError
            except ValueError:
                error_message.set(tr('Enter a whole number from 1 to {0}.').format(available_cpus()))
                return
            locale = next(key for key, name in LANGUAGES.items() if name == language.get())
            try:
                project = self.form(skip=(("solver", "cpu_threads"),))
                project["solver"]["cpu_threads"] = count
                self.preferences_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(self.preferences_path, lambda stream: json.dump(
                    {"language": locale, "cpu_threads": count}, stream, indent=2))
            except (OSError, ValueError) as error:
                error_message.set(str(error))
                return
            dialog.destroy()
            self.apply_preferences(locale, count, project)

        ttk.Button(buttons, text=tr('Cancel'), command=dialog.destroy).pack(side="left", padx=(0, 5))
        ttk.Button(buttons, text=tr('Apply'), style="Accent.TButton", command=apply).pack(side="left")
        dialog.bind("<Escape>", lambda _: dialog.destroy())
        dialog.bind("<Return>", lambda _: apply())
        dialog.grab_set()
        spinbox.focus_set()

    def apply_preferences(self, locale, count, project):
        self.default_threads = count
        changed = project != self.project
        self.project = project
        self.set_dirty(self.dirty or changed)
        if locale == self.language:
            self.refresh_form()
        else:
            showing_results = self.viewport_mode.get() == tr('Results')
            active_tab = self.notebook.index(self.notebook.select())
            camera = self.view.yaw, self.view.pitch
            window_geometry = self.root.geometry()
            progress_value = self.progress["value"]
            self.set_playing(False)
            for view in (self.view, self.plot):
                if view.pending is not None:
                    view.after_cancel(view.pending)
            for widget in self.root.winfo_children():
                widget.destroy()
            self.language = locale
            set_language(locale)
            self.build()
            self.root.geometry(window_geometry)
            self.progress["value"] = progress_value
            self.set_dirty(self.dirty)
            self.refresh_form()
            self.notebook.select(self.tab_pages[active_tab])
            self.viewport_mode.set(tr('Results' if showing_results else 'Model'))
            self.change_view()
            self.view.yaw, self.view.pitch = camera
            self.view.schedule()
            self.display_trace()
            if self.data:
                self.plot.index = self.index
                self.render_telemetry(self.data.rows[self.index], self.data.rows[-1, 0])
                self.drag_sync = True
                self.slider.set(self.index)
                self.drag_sync = False
                self.progress_text.set(tr(self.data.status))
        self.status_text.set(tr('Settings saved  ·  {0} CPU threads for the next run').format(count))

    def style(self):
        self.root.configure(background=BG)
        self.root.option_add("*Font", (FONT, 10))
        self.root.option_add("*TCombobox*Listbox.font", (FONT, 10))
        self.root.option_add("*Menu.tearOff", False)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=INK, font=(FONT, 10), borderwidth=1)
        style.configure("TButton", padding=(10, 4), background=PANEL, bordercolor=BORDER,
                        lightcolor=PANEL, darkcolor=PANEL, focusthickness=1, focuscolor=LINK)
        style.map("TButton", background=[("pressed", ACTIVE), ("active", "#e7f0f6")],
                  foreground=[("disabled", "#8193a0")])
        style.configure("Accent.TButton", background=LINK, foreground="#fff", bordercolor=LINK,
                        darkcolor=LINK, lightcolor=LINK, padding=(13, 5))
        style.map("Accent.TButton", background=[("disabled", "#6d8da0"), ("active", "#217a9e")],
                  foreground=[("disabled", "#edf2f6")])
        style.configure("Mode.TButton", padding=(13, 4))
        style.map("Mode.TButton", background=[("selected", ACTIVE), ("active", "#e7f0f6")],
                  foreground=[("selected", "#124d6a"), ("disabled", "#8193a0")])
        style.configure("TEntry", padding=(5, 4), fieldbackground=FIELD, bordercolor=BORDER)
        style.configure("TCombobox", padding=(6, 3), fieldbackground=FIELD,
                        arrowcolor=LINK, bordercolor=BORDER)
        style.map("TCombobox", fieldbackground=[("readonly", FIELD), ("disabled", BG)],
                  selectbackground=[("readonly", FIELD)], selectforeground=[("readonly", INK)])
        style.configure("TNotebook", background=PANEL, borderwidth=0, tabmargins=(10, 0, 0, 0))
        style.configure("TNotebook.Tab", padding=(14, 6), bordercolor=BORDER,
                        background=BG, focuscolor=PANEL, lightcolor=PANEL)
        style.map("TNotebook.Tab", foreground=[("selected", LINK)], background=[("selected", PANEL)])
        style.configure("TCheckbutton", background=PANEL, padding=(0, 3))
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, borderwidth=0,
                        rowheight=29, indent=15)
        style.map("Treeview", background=[("selected", ACTIVE)], foreground=[("selected", "#124d6a")])
        style.configure("Horizontal.TProgressbar", bordercolor=BORDER, troughcolor="#e0e9ef",
                        background="#4188a7", lightcolor="#4188a7", darkcolor="#4188a7")
        style.configure("Horizontal.TScale", background=BG, troughcolor="#c9dae5")

    def label(self, parent, value=None, *, variable=None, bg=PANEL, fg=INK, size=10,
              bold=False, mono=False, **kw):
        return tk.Label(parent, text=value, textvariable=variable, bg=bg, fg=fg,
                        font=(MONO if mono else FONT, size, "bold" if bold else "normal"), **kw)

    def separator(self, widget, side="top", fill="x", **kwargs):
        return tk.Frame(widget, bg=BORDER, height=1, width=1).pack(side=side, fill=fill, **kwargs)

    def build(self):
        self.style()
        self.root.title(tr('Chrono Test Bench'))
        w = min(1460, self.root.winfo_screenwidth()-40)
        h = min(920, self.root.winfo_screenheight()-85)
        self.root.geometry(f"{max(1050,w)}x{max(660,h)}+38+43")
        self.root.minsize(1010, 650)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.build_menu()
        header = tk.Frame(self.root, bg=PANEL)
        header.pack(fill="x")
        nameplate = tk.Frame(header, bg=PANEL)
        nameplate.pack(side="left", padx=15, pady=7)
        self.label(nameplate, tr("Chrono Test Bench"), size=13, bold=True).pack(side="left")
        self.engine_label = tk.StringVar(value="PyChrono")
        try:
            from .solver import engine_version
            self.engine_label.set(f"PyChrono {engine_version()}")
        except ImportError:
            self.engine_label.set(tr('PyChrono unavailable'))
        self.label(header, variable=self.engine_label, fg=MUTED, mono=True, size=9).pack(
            side="right", padx=16)
        self.settings_button = ttk.Button(header, text=tr('Settings…'), command=self.settings_dialog)
        self.settings_button.pack(side="right", pady=4)
        self.study_button = ttk.Button(header, text=tr("Study…"), command=self.open_study)
        self.study_button.pack(side="right", pady=4, padx=6)
        self.separator(self.root)
        toolbar = tk.Frame(self.root, bg=BG)
        toolbar.pack(fill="x", padx=13, pady=7)
        tools = tk.Frame(toolbar, bg=BG)
        tools.pack(side="left")
        for label, command in ((tr('New'), self.new_project), (tr('Open…'), self.open_file),
                               (tr('Save'), self.save_dialog)):
            ttk.Button(tools, text=label, command=command, width=7).pack(side="left", padx=(0, 4))
        examples = ttk.Menubutton(tools, text=tr('Examples'), width=9, menu=self.examples_menu)
        examples.pack(side="left", padx=(1, 4))
        self.separator(toolbar, "left", "y", padx=9, pady=2)
        self.mode_buttons = {}
        for mode, label in MODES.items():
            button = ttk.Button(toolbar, text=tr(label), command=lambda key=mode: self.set_mode(key),
                                width=7, style="Mode.TButton")
            button.pack(side="left", padx=(0, 4))
            self.mode_buttons[mode] = button
        self.separator(toolbar, "left", "y", padx=9, pady=2)
        self.start_button = ttk.Button(toolbar, text=tr('▶ Run'), style="Accent.TButton",
                                       command=self.run, width=9)
        self.start_button.pack(side="left", padx=(0, 5))
        self.pause_button = ttk.Button(toolbar, text=tr('Pause'), command=self.pause, width=7, state="disabled")
        self.pause_button.pack(side="left", padx=(0, 5))
        self.stop_button = ttk.Button(toolbar, text=tr('Stop'), command=self.stop, width=7, state="disabled")
        self.stop_button.pack(side="left")
        self.export_button = ttk.Button(toolbar, text=tr('Export results…'), command=self.export_results,
                                        state="disabled")
        self.export_button.pack(side="right")
        self.separator(self.root)

        bottom = tk.Frame(self.root, bg=PANEL)
        bottom.pack(side="bottom", fill="x")
        self.separator(bottom)
        self.status_text = tk.StringVar()
        self.label(bottom, variable=self.status_text, fg=MUTED, size=9).pack(
            side="left", padx=11, pady=4)
        self.progress = ttk.Progressbar(bottom, length=119, maximum=1)
        self.progress.pack(side="right", padx=(5, 14))
        self.progress_text = tk.StringVar(value=tr('Ready'))
        self.label(bottom, variable=self.progress_text, fg=LINK, size=9).pack(side="right", padx=5)

        work = tk.Frame(self.root, bg=BG)
        work.pack(expand=True, fill="both")
        work.grid_rowconfigure(0, weight=1)
        work.grid_columnconfigure(1, weight=1)
        left = tk.Frame(work, bg=PANEL, width=228, highlightbackground=BORDER, highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_propagate(False)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(2, weight=1)
        self.label(left, tr('Project tree'), bold=True, anchor="w", padx=11, pady=7).grid(row=0, column=0, sticky="ew")
        tk.Frame(left, height=1, bg=BORDER).grid(row=1, column=0, sticky="ew")
        self.tree = ttk.Treeview(left, show="tree", padding=(3, 6, 2, 0), selectmode="browse")
        self.tree.grid(row=2, column=0, sticky="nsew")
        self.tree.column("#0", stretch=True, minwidth=80)
        self.tree.tag_configure("root", foreground="#2b4d63", font=(FONT, 10, "bold"))
        self.tree.bind("<<TreeviewSelect>>", self.tree_selected)
        info = tk.Frame(left, bg=PANEL)
        info.grid(row=3, column=0, sticky="ew")
        self.separator(info)
        self.label(info, tr('Specimen summary'), bold=True, anchor="w").pack(fill="x", padx=11, pady=(8, 2))
        self.model_summary = tk.StringVar()
        self.label(info, variable=self.model_summary, fg=MUTED,
                   justify="left", anchor="w", size=9, wraplength=184).pack(fill="x", padx=11, pady=(1, 12))

        panel = tk.Frame(work, bg=PANEL, width=326, highlightbackground=BORDER, highlightthickness=1)
        panel.grid(row=0, column=2, sticky="nsew")
        panel.pack_propagate(False)
        self.properties_title = tk.StringVar(value=tr('Properties'))
        self.label(panel, variable=self.properties_title, bold=True, anchor="w", padx=11, pady=7).pack(fill="x")
        self.notebook = ttk.Notebook(panel)
        self.notebook.pack(expand=True, fill="both")
        self.tab_pages = [ttk.Frame(self.notebook) for _ in range(3)]
        self.tabs = [self.scrollable_panel(page) for page in self.tab_pages]
        for page, label in zip(self.tab_pages, (tr('Load case'), tr('Solver'), tr('Specimen'))):
            self.notebook.add(page, text=label)

        center = tk.Frame(work, bg=BG)
        center.grid(row=0, column=1, sticky="nsew")
        self.build_center(center)

    def scrollable_panel(self, page):
        canvas = tk.Canvas(page, background=PANEL, highlightthickness=0)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.configure(yscrollcommand=scrollbar.set)
        body = tk.Frame(canvas, bg=PANEL, padx=10, pady=10)
        item = canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(item, width=event.width))
        body.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox(item)))
        canvas.bind("<Button-4>", lambda _: canvas.yview_scroll(-2, "units"))
        canvas.bind("<Button-5>", lambda _: canvas.yview_scroll(2, "units"))
        canvas.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-2 if event.delta > 0 else 2, "units"))
        return body

    def build_menu(self):
        bar = tk.Menu(self.root, bg=PANEL, fg=INK, activebackground=ACTIVE, activeforeground=LINK)
        self.root.config(menu=bar)
        apple = self.root.tk.call("tk", "windowingsystem") == "aqua"
        commands = {
            tr('File'): [(tr('New project'), self.new_project, "Ctrl+N"), (tr('Open…'), self.open_file, "Ctrl+O"),
                   (tr('Save project'), self.save_dialog, "Ctrl+S"), (tr('Save project as…'), self.save_as, "Ctrl+Shift+S"),
                   (tr('Export results…'), self.export_results, ""),
                   (tr('Quit'), self.close, "")],
            tr('Examples'): [(tr('Rectangular beam · Tension'), lambda: self.open_example("stretch"), ""),
                   (tr('Rectangular beam · Torsion'), lambda: self.open_example("twist"), ""),
                   (tr('Rectangular beam · Bending'), lambda: self.open_example("bend"), ""),
                   (tr("Rectangular beam · Cyclic torsion"), self.open_cycle_example, ""),
                   (tr("Cantilever convergence · 3 × 3"), lambda: self.open_study(convergence=True, example=True), "")],
            tr('Studies'): [(tr("New parameter sweep…"), self.open_study, ""),
                   (tr("New convergence study…"), lambda: self.open_study(convergence=True), ""),
                   (tr("Open study…"), self.choose_study, "")],
            tr('View'): [(tr('Fit view'), lambda: self.view.fit(), "Home"),
                   (tr('Show reference line'), self.toggle_reference, ""), (tr('Show node centers'), self.toggle_nodes, "")],
            tr('Help'): [(tr('Controls'), self.help, ""), (tr('Solver log'), self.show_log, "")],
        }
        for label, items in commands.items():
            submenu = tk.Menu(bar, tearoff=False, bg=PANEL, fg=INK, activebackground=ACTIVE)
            for text, command, shortcut in items:
                submenu.add_command(label=text, command=command, accelerator=shortcut.replace("Ctrl+", "Command+") if apple else shortcut)
            bar.add_cascade(label=label, menu=submenu)
            if label == tr('Examples'):
                self.examples_menu = submenu
        for event, command in (("<Control-n>", self.new_project), ("<Control-o>", self.open_file),
                               ("<Control-s>", self.save_dialog), ("<Control-Shift-S>", self.save_as),
                               ("<F5>", self.run), ("<F6>", self.pause)):
            self.root.bind(event.replace("Control", "Command") if apple else event,
                           lambda _, call=command: call())

    def build_center(self, center):
        head = tk.Frame(center, bg=PANEL)
        head.pack(fill="x")
        self.label(head, tr('3D view'), bold=True, anchor="w", padx=11, pady=6).pack(side="left")
        self.viewport_mode = tk.StringVar(value=tr('Model'))
        selector = ttk.Combobox(head, state="readonly", values=(tr('Model'), tr('Results')),
                                textvariable=self.viewport_mode, width=7)
        selector.pack(side="left", padx=(2, 6))
        selector.bind("<<ComboboxSelected>>", self.change_view)
        ttk.Button(head, text=tr('Fit'), command=lambda: self.view.fit(), padding=(7, 2)).pack(
            side="right", padx=6, pady=3)
        camera = ttk.Combobox(head, width=10, values=(tr('Isometric'), tr('Front XZ'), tr('Top XY'), tr('Side YZ')),
                              state="readonly")
        camera.current(0)
        camera.pack(side="right", padx=2, pady=4)
        camera.bind("<<ComboboxSelected>>", lambda _: self.view.camera(camera.get()))
        self.view = SpecimenView(center)
        self.root.bind("<Home>", lambda event: self.view.fit() if not isinstance(
            event.widget, (ttk.Entry, tk.Entry)) else None)
        self.view.pack(fill="both", expand=True)

        timeline = self.timeline = tk.Frame(center, bg=BG)
        timeline.pack(fill="x")
        self.program_position = self.label(center, bg=PANEL, fg=LINK, anchor="w", padx=9, pady=4, width=1)
        self.play_button = ttk.Button(timeline, text=tr('▶ Play'), command=self.replay, state="disabled", width=8)
        self.play_button.pack(side="left", padx=(7, 1), pady=5)
        self.previous = ttk.Button(timeline, text="‹", command=lambda: self.seek(self.index-1),
                                   width=2, state="disabled")
        self.previous.pack(side="left", padx=2)
        self.next = ttk.Button(timeline, text="›", command=lambda: self.seek(self.index+1),
                               width=2, state="disabled")
        self.next.pack(side="left", padx=(2, 7))
        self.slider = ttk.Scale(timeline, from_=0, to=1, command=self.slider_seek, state="disabled")
        self.slider.pack(side="left", fill="x", expand=True, padx=3)
        self.speed = ttk.Combobox(timeline, values=("0.25×", "0.5×", "1×", "2×", "5×"),
                                 state="readonly", width=5)
        self.speed.set("1×")
        self.speed.pack(side="right", padx=(1, 8))
        self.speed.bind("<<ComboboxSelected>>", self.update_play_speed)
        self.sample_label = tk.StringVar(value="— / — s")
        self.label(timeline, variable=self.sample_label, bg=BG, fg=MUTED, mono=True, size=9).pack(
            side="right", padx=5)

        self.separator(center)
        chart_header = tk.Frame(center, bg=PANEL)
        chart_header.pack(fill="x")
        self.axes_button = ttk.Button(chart_header, text=tr("Axes…"),
                                      command=lambda: self.plot.edit_axes(self.plot.schedule))
        self.axes_button.pack(side="right", padx=(3, 7), pady=3)
        self.label(chart_header, tr('Response'), bold=True, anchor="w", padx=11, pady=7).pack(side="left")
        self.sample_values = tk.StringVar()
        self.x_menu = ttk.Combobox(chart_header, state="readonly", width=8, values=(tr('Time'), tr('Load response')))
        self.x_menu.current(0)
        self.x_menu.pack(side="left", padx=(6, 4), pady=4)
        self.x_menu.bind("<<ComboboxSelected>>", self.plot_settings)
        self.y_menu = ttk.Combobox(chart_header, state="readonly", width=19)
        self.y_menu.pack(side="left", padx=2, pady=4)
        self.y_menu.bind("<<ComboboxSelected>>", self.plot_settings)
        self.label(chart_header, variable=self.sample_values, fg=LINK, size=9).pack(side="right", padx=5)
        self.plot = ResultPlot(center, self.seek)
        self.plot.pack(fill="x")

    def set_project(self, project, path=None):
        self.data = None
        self.properties_title.set(tr('Properties'))
        self.live_rows, self.live_poses, self.live_stages = [], [], []
        self.program_position.pack_forget()
        self.replay_times = []
        self.project = validate_project(copy.deepcopy(project))
        self.context.clear()
        self.path = path
        self.set_playing(False)
        self.set_dirty(False)
        self.refresh_form()
        self.viewport_mode.set(tr('Model'))
        self.view.configure_project(self.project, initial_pose(self.project))
        self.display_trace()
        self.progress["value"] = 0
        self.progress_text.set(tr('Ready'))
        self.status_text.set(tr('Project opened') if path else tr('Ready  ·  Drag to orbit, right-drag to pan, scroll to zoom'))

    def set_result(self, result, path):
        self.set_project(result.project)
        self.data = result
        self.replay_times = result.rows[:, 0]
        self.viewport_mode.set(tr('Results'))
        self.view.configure_project(result.project, initial_pose(result.project))
        self.display_trace()
        self.seek(len(result.rows) - 1)
        self.view.fit()
        self.progress_text.set(tr(result.status))
        self.progress["value"] = 1
        self.status_text.set(tr('Opened results  ·  {0}').format(path.name))
        self.update_tree()

    def allow_switch(self):
        if self.process:
            self.status_text.set(tr('Stop the current run before changing projects'))
            return False
        if not self.dirty:
            return True
        decision = messagebox.askyesnocancel(tr('Save project'), tr('Save changes to the current project?'), parent=self.root)
        return decision is not None and (not decision or self.save_dialog())

    def set_dirty(self, value):
        self.dirty = value
        name = self.project["name"]
        self.root.title(tr('{0}{1} — Chrono Test Bench').format(name, ' *' if value else ''))

    def field_changed(self, *_):
        self.set_dirty(True)

    def input_row(self, parent, section, key, label, unit="", mapping=None, boolean=False):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=3)
        value = self.project[section][key] if section else self.project[key]
        if boolean:
            var = tk.BooleanVar(value=value)
            widget = ttk.Checkbutton(row, text=label, variable=var, command=self.update_visibility)
            widget.pack(side="left")
        else:
            if mapping:
                mapping = {choice: tr(caption) for choice, caption in mapping.items()}
            display = mapping[value] if mapping else (f"{value:g}" if isinstance(value, (int, float)) else value)
            var = tk.StringVar(value=display)
            self.label(row, label, anchor="w",
                       width=(19 if self.language == "en" else 11) if section else 7,
                       size=9).pack(side="left")
            if unit:
                self.label(row, unit, fg=MUTED, anchor="w", size=9).pack(side="right", padx=(6, 0))
            if mapping:
                widget = ttk.Combobox(row, textvariable=var, state="readonly",
                                      values=list(mapping.values()), width=8)
            else:
                widget = ttk.Entry(row, textvariable=var, width=8)
                widget.bind("<Return>", self.apply_edits)
                widget.bind("<FocusOut>", self.apply_edits)
            widget.pack(side="left", fill="x", expand=True)
        var.trace_add("write", self.field_changed)
        self.fields[(section, key)] = (var, value, mapping)
        self.bound_widgets.append((widget, "readonly" if mapping else "normal"))
        return row, widget

    def block(self, parent, label):
        frame = tk.Frame(parent, bg=PANEL)
        frame.pack(fill="x", pady=(0, 10))
        self.label(frame, label, anchor="w", bold=True, size=10).pack(fill="x", pady=(0, 3))
        self.separator(frame)
        return frame

    def refresh_form(self):
        self.fields.clear()
        self.bound_widgets.clear()
        for tab in self.tabs:
            for child in tab.winfo_children():
                child.destroy()
        trial, solve, model = self.tabs
        p = self.project
        mode = p["test"]["mode"]
        program = self.block(trial, tr('Load Program'))
        if "program" in p:
            stages = program_schedule(p["program"])
            summary = tr("{0} scheduled steps · Duration {1:.6g} s").format(len(stages), stages[-1].end)
            self.label(program, summary, fg=MUTED, anchor="w", size=9).pack(fill="x", pady=(3, 0))
        editor = ttk.Button(program, text=tr('Edit Program…' if "program" in p else 'Create Program…'),
                            command=self.edit_program)
        editor.pack(anchor="w", pady=(4, 0))
        self.bound_widgets.append((editor, "normal"))
        if "program" not in p:
            test = self.block(trial, tr(MODES[mode] + ' loading'))
            _, control = self.input_row(test, "test", "control", tr('Control'),
                                        mapping={key: description[0] for key, description in CONTROLS[mode].items()})
            control.bind("<<ComboboxSelected>>", self.control_changed)
            _, unit = CONTROLS[mode][p["test"]["control"]]
            self.input_row(test, "test", "target", tr('Target'), unit)
            if mode == "bend":
                self.input_row(test, "test", "bend_plane", tr('Bending plane'),
                               mapping={"XZ":tr('XZ plane'),"XY":tr('XY plane')})
            if mode == "twist":
                _, axial = self.input_row(test, "test", "axial", tr('Axial constraint'), mapping=AXIAL)
                axial.bind("<<ComboboxSelected>>", self.axial_changed)
            if mode == "bend" or (mode == "twist" and p["test"]["axial"] == "force"):
                self.input_row(test, "test", "preload_N", tr('Concurrent axial force'), "N")
            note = {"stretch": tr('The fixed end is clamped. The loaded end translates along the specimen axis with its orientation held.'),
                    "twist": tr('The fixed end is clamped. The loaded end rotates about the specimen axis.'),
                    "bend": tr('The loaded end can translate. Positive loading points along +Y or +Z in the selected plane.')}
            self.label(test, note[mode], fg=MUTED, size=9, wraplength=265,
                       justify="left", anchor="w").pack(fill="x", pady=(4, 0))
        timing = self.block(trial, tr('Time control'))
        self.input_row(timing, "solver", "dt_ms", tr('Time step'), "ms")
        if "program" not in p:
            self.input_row(timing, "solver", "ramp_s", tr('Ramp duration'), "s")
            self.input_row(timing, "solver", "hold_s", tr('Hold duration'), "s")
        gravity = self.block(trial, tr('Gravity'))
        self.input_row(gravity, "solver", "gravity", tr('Enable gravity'), boolean=True)
        self.gravity_widgets = [
            self.input_row(gravity, "solver", "gravity_axis", tr('Direction'), mapping={a: a for a in AXES})[1],
            self.input_row(gravity, "solver", "gravity_ms2", tr('Acceleration'), "m/s²")[1],
        ]
        solver = self.block(solve, tr('Time integration'))
        self.input_row(solver, "solver", "integrator", tr('Integrator'),
                       mapping=INTEGRATORS)
        self.input_row(solver, "solver", "samples_hz", tr('Sample rate'), "Hz")
        self.input_row(solver, "solver", "cpu_threads", tr('CPU threads'))
        self.label(solver, tr('Sparse LU · Beam and end fixtures'), fg=MUTED, size=9,
                   anchor="w").pack(fill="x", pady=7)
        identity = self.block(model, tr('Project'))
        self.input_row(identity, "", "name", tr('Name'))
        shape = self.block(model, tr('Specimen geometry'))
        for name, label, unit in (("length_mm",tr('Length'),"mm"), ("width_mm",tr('Width (Y)'),"mm"),
                                  ("height_mm",tr('Thickness (Z)'),"mm"), ("elements",tr('Beam elements'),"")):
            self.input_row(shape, "beam", name, label, unit)
        material = self.block(model, tr('Section material'))
        for name, label, unit in (("young_MPa",tr("Young's modulus"),"MPa"), ("poisson",tr("Poisson's ratio"),""),
                                  ("density",tr('Density'),"kg/m³"), ("damping_s",tr('Stiffness damping'),"s")):
            self.input_row(material, "beam", name, label, unit)
        self.update_visibility()
        self.update_tree()
        self.metric_options()

    def update_visibility(self):
        var = self.fields.get(("solver", "gravity"))
        if var:
            enabled = var[0].get() and self.process is None
            for widget in self.gravity_widgets:
                widget.state(["!disabled"] if enabled else ["disabled"])

    def form(self, *, skip=(), validate=True):
        p = copy.deepcopy(self.project)
        for index, (var, original, mapping) in self.fields.items():
            if index in skip:
                continue
            section, key = index
            owner = p[section] if section else p
            value = var.get()
            try:
                if mapping:
                    value = next(choice for choice, label in mapping.items() if label == value)
                elif isinstance(original, bool):
                    value = bool(value)
                elif isinstance(original, (int, float)):
                    value = float(value.strip())
                else:
                    value = value.strip()
            except (ValueError, StopIteration) as error:
                raise ValueError(tr('Invalid value for {0}.').format(key)) from error
            owner[key] = value
        return validate_project(p) if validate else p

    def apply_edits(self, _event=None):
        if self.process:
            return
        try:
            p = self.form()
        except ValueError:
            return
        geometry = p[p["kind"]] != self.project[self.project["kind"]]
        changed = p != self.project
        self.project = p
        if changed:
            self.set_dirty(True)
            if geometry:
                self.viewport_mode.set(tr('Model'))
                self.view.configure_project(p, initial_pose(p))
            self.update_tree()

    def edit_program(self):
        if self.process:
            return
        try:
            project = self.form()
        except ValueError as error:
            self.alert(tr('Check the input values'), error)
            return

        def apply(edited):
            self.project = edited
            self.set_dirty(True)
            self.refresh_form()
            self.notebook.select(self.tab_pages[0])

        ProgramEditor(self.root, project, apply)

    def set_mode(self, mode):
        if self.process or "program" in self.project or mode == self.project["test"]["mode"]:
            return
        try:
            p = self.form()
        except ValueError as error:
            self.alert(tr('Check the input values'), error)
            return
        self.context[p["test"]["mode"]] = copy.deepcopy(p["test"])
        test = copy.deepcopy(self.context.get(mode, default_test(mode)))
        p["test"] = test
        self.project = p
        self.set_dirty(True)
        self.refresh_form()
        self.notebook.select(self.tab_pages[0])

    def control_changed(self, _):
        old = self.project["test"]["control"]
        try:
            p = self.form(skip=(("test", "target"),), validate=False)
            mode, control = p["test"]["mode"], p["test"]["control"]
            target = TARGETS[mode][control]
            p["test"]["target"] = target
            self.project = validate_project(p)
            self.refresh_form()
        except ValueError as error:
            var, _, mapping = self.fields[("test", "control")]
            var.set(mapping[old])
            self.alert(tr('Check the input values'), error)

    def axial_changed(self, _):
        try:
            self.project = self.form()
            self.refresh_form()
        except ValueError as error:
            var, _, mapping = self.fields[("test", "axial")]
            var.set(mapping[self.project["test"]["axial"]])
            self.alert(tr('Check the input values'), error)

    def update_tree(self):
        p = self.project
        for mode, button in self.mode_buttons.items():
            if "program" in p:
                button.state(["disabled", "!selected"])
            else:
                button.state(["!disabled", "selected" if mode == p["test"]["mode"] else "!selected"])
        for node in self.tree.get_children():
            self.tree.delete(node)
        tree = self.tree
        tree.insert("", "end", iid="project", text="▣  " + p["name"], tags=("root",), open=True)
        tree.insert("project", "end", iid="model", text=tr('Model'), open=True)
        tree.insert("model", "end", iid="specimen", text=tr('Euler–Bernoulli beam'))
        tree.insert("model", "end", iid="root_fixture", text=tr('Fixed end'))
        tree.insert("model", "end", iid="tip_fixture", text=tr('Loaded end'))
        tree.insert("project", "end", iid="load", text=tr('Load case'), open=True)
        mode, control = p["test"]["mode"], p["test"]["control"]
        if "program" in p:
            tree.insert("load", "end", iid="program", text=tr("Load Program"), open=True)
            for number, step in enumerate(p["program"]["steps"], 1):
                tree.insert("program", "end", iid=f"step{number}", text=f"{number}  {step['name']}")
            if "repeat" in p["program"]:
                repeat = p["program"]["repeat"]
                tree.insert("program", "end", iid="repeat", text=tr("Repeat {0:g}–{1:g} · {2:g} cycles").format(
                    repeat["first"], repeat["last"], repeat["count"]))
        else:
            tree.insert("load", "end", iid="mode",
                        text=f"{tr(MODES[mode])} · {tr(CONTROLS[mode][control][0])}")
        tree.insert("load", "end", iid="solver", text=tr('Solver settings'))
        tree.insert("project", "end", iid="results", text=tr('Results'), open=True)
        if self.data:
            stamp = f" · {tr(self.data.status)}"
            if self.data.project != self.project:
                stamp = tr(' · Previous case')
            tree.insert("results", "end", iid="trace", text=tr('{0} frames').format(len(self.data.rows)) + stamp)
        b = p["beam"]
        summary = (tr('Rectangular section\n{0:g} × {1:g} × {2:g} mm\n{3} beam elements').format(b['length_mm'], b['width_mm'], b['height_mm'], int(b['elements'])))
        self.model_summary.set(summary)

    def tree_selected(self, _):
        selected = self.tree.selection()
        if not selected:
            return
        item = selected[0]
        if item in ("project", "model", "specimen"):
            self.notebook.select(self.tab_pages[2])
            self.viewport_mode.set(tr('Model'))
            self.change_view()
        elif item in ("load", "mode", "root_fixture", "tip_fixture", "program", "repeat") or item.startswith("step"):
            self.notebook.select(self.tab_pages[0])
        elif item == "solver":
            self.notebook.select(self.tab_pages[1])
        elif item in ("results", "trace"):
            self.viewport_mode.set(tr('Results'))
            self.change_view()

    def new_project(self):
        if self.allow_switch():
            self.set_project(default_project(cpu_threads=self.default_threads))

    def open_example(self, name):
        if self.allow_switch():
            self.set_project(default_project(name, self.default_threads))

    def open_cycle_example(self):
        if self.allow_switch():
            self.set_project(cycle_example(self.default_threads))

    def study_available(self):
        if self.process:
            self.status_text.set(tr("Finish the single run before starting a study."))
            return False
        if self.study_window:
            if self.study_window.runner:
                self.study_window.lift()
                return False
            self.study_window.close()
        return True

    def open_study(self, convergence=False, example=False):
        if not self.study_available():
            return
        try:
            project = beam_example() if example else self.form()
            self.study_window = StudyWindow(self, project, convergence=convergence)
        except ValueError as error:
            self.alert(tr("Check the input values"), error)

    def choose_study(self):
        path = filedialog.askopenfilename(parent=self.root, title=tr("Open study…"),
                                           filetypes=[(tr("Study manifest"), MANIFEST)])
        if path:
            try:
                self.open_study_path(Path(path))
            except (OSError, ValueError) as error:
                self.alert(tr("Cannot open file"), error)

    def open_study_path(self, path):
        if not self.study_available():
            return
        study = load_study(path)
        directory = path if path.is_dir() else path.parent
        self.study_window = StudyWindow(self, study["project"], directory=directory)

    def open_file(self):
        if self.process:
            return
        path = filedialog.askopenfilename(parent=self.root, title=tr('Open project or results'),
                                          filetypes=[(tr('Projects and results'), ("*.json", "*.npz")),
                                                     (tr('Project'), "*.chrono.json"), (tr('Results'), "*.npz")])
        if not path or not self.allow_switch():
            return
        try:
            path = Path(path)
            if path.name == MANIFEST:
                self.open_study_path(path)
            elif path.suffix.lower() == ".npz":
                self.set_result(load_results(path), path)
            else:
                self.set_project(load_project(path), path)
        except (OSError, ValueError) as error:
            self.alert(tr('Cannot open file'), error)

    def save_as(self):
        return self.save_dialog(choose_path=True)

    def save_dialog(self, choose_path=False):
        if self.process:
            return False
        try:
            project = self.form()
            path = self.path
            if path is None or choose_path:
                default = (self.path.name if self.path else project["name"].replace("/", " ") + ".chrono.json")
                selection = filedialog.asksaveasfilename(parent=self.root, title=tr('Save project'),
                                                         initialfile=default, defaultextension=".chrono.json",
                                                         filetypes=[(tr('Chrono Workbench project'), "*.chrono.json")])
                if not selection:
                    return False
                path = Path(selection)
            save_project(path, project)
            self.path = path
            self.project = project
            self.set_dirty(False)
            self.update_tree()
            self.status_text.set(tr('Saved  ·  ') + path.name)
            return True
        except (OSError, ValueError) as error:
            self.alert(tr('Cannot save project'), error)
            return False

    def export_results(self):
        if self.process or self.data is None:
            return
        choice = filedialog.asksaveasfilename(parent=self.root, title=tr('Save results or export response'),
                                              initialfile="response.npz", defaultextension=".npz",
                                              filetypes=[(tr('Project and trajectory'), "*.npz"), (tr('Response data'), "*.csv")])
        if not choice:
            return
        path = Path(choice)
        try:
            if path.suffix.lower() == ".csv":
                export_csv(path, self.data)
            else:
                save_results(path, self.data)
            self.status_text.set(tr('Exported  ·  ') + path.name)
        except (OSError, ValueError) as error:
            self.alert(tr('Cannot export results'), error)

    def run(self):
        if self.process:
            return
        if self.study_window and self.study_window.runner:
            self.status_text.set(tr("Finish the active study before starting a single run."))
            self.study_window.lift()
            return
        try:
            project = self.form()
            threads = int(project["solver"]["cpu_threads"])
            if threads > available_cpus():
                raise ValueError(tr('This computer allows {0} CPU threads. Adjust CPU threads in Settings.')
                                 .format(available_cpus()))
        except ValueError as error:
            self.alert(tr('Check the input values'), error)
            return
        command = [sys.executable, "-B", "-u", "-m", "chrono_test_bench.solver"]
        env = os.environ.copy()
        env.update(CHRONO_UI_LANGUAGE=self.language, OMP_NUM_THREADS=str(threads),
                   OMP_THREAD_LIMIT=str(threads), OPENBLAS_NUM_THREADS="1")
        process = None
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
            process.stdin.write(json.dumps(project, allow_nan=False) + "\n")
            process.stdin.flush()
        except OSError as error:
            if process is not None:
                process.terminate()
                process.wait()
            self.alert(tr('Cannot start Chrono'), error)
            return
        self.project = self.run_project = project
        self.properties_title.set(tr('Properties'))
        self.process = process
        self.paused = self.stopping = False
        self.diagnostics.clear()
        self.set_playing(False)
        self.live_rows, self.live_poses, self.live_stages = [], [], []
        self.status = ""
        self.run_started = time.monotonic()
        self.last_chart_refresh = -float("inf")
        self.plot.rows = None
        self.program_position.pack_forget()
        self.duration = run_duration(project)
        self.viewport_mode.set(tr('Results'))
        self.view.configure_project(project, initial_pose(project))
        self.progress["value"] = 0
        self.progress_text.set(tr('Initializing'))
        self.status_text.set(tr('Preparing the Chrono model and fixtures'))
        self.update_tree()
        self.metric_options()
        self.set_running(True)

        def read_events():
            for line in process.stdout:
                try:
                    self.messages.put(json.loads(line))
                except json.JSONDecodeError:
                    self.diagnostics.append(line.rstrip())
            code = process.wait()
            error_reader.join()
            self.messages.put({"event": "exited", "code": code})

        def read_errors():
            for line in process.stderr:
                self.diagnostics.append(line.rstrip())

        error_reader = threading.Thread(target=read_errors, daemon=True)
        error_reader.start()
        threading.Thread(target=read_events, daemon=True).start()

    def set_running(self, running):
        enabled = "disabled" if running else "normal"
        self.start_button.configure(state=enabled)
        self.pause_button.configure(state="normal" if running else "disabled", text=tr('Pause'))
        self.stop_button.configure(state="normal" if running else "disabled")
        self.settings_button.configure(state=enabled)
        self.study_button.configure(state=enabled)
        for button in self.mode_buttons.values():
            button.configure(state="disabled" if running or "program" in self.project else "normal")
        for widget, state in self.bound_widgets:
            widget.configure(state="disabled" if running else state)
        if not running:
            self.update_visibility()
        self.set_replay_widgets(self.data is not None and not running)

    def send(self, text):
        if self.process:
            try:
                self.process.stdin.write(text + "\n")
                self.process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass

    def pause(self):
        if self.process and not self.stopping:
            self.paused = not self.paused
            self.send("pause" if self.paused else "resume")
            self.pause_button.configure(text=tr('Resume') if self.paused else tr('Pause'))
            self.progress_text.set(tr('Paused') if self.paused else tr('Solving'))
            if self.paused and self.live_rows:
                self.display_trace(live=True)

    def stop(self):
        if self.process and not self.stopping:
            self.stopping = True
            self.send("stop")
            self.pause_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")
            self.progress_text.set(tr('Stopping'))

    def poll(self):
        rendered = False
        for _ in range(400):
            try:
                item = self.messages.get_nowait()
            except queue.Empty:
                break
            event = item["event"]
            if event == "sample":
                self.live_rows.append(item["row"])
                self.live_poses.append(item["pose"])
                rendered = True
            elif event == "ready":
                self.engine_label.set(f"PyChrono {item['version']}")
                if not self.stopping and not self.paused:
                    self.progress_text.set(tr('Solving'))
                self.status_text.set(tr('Integrating dynamics in Chrono · {0} CPU threads')
                                     .format(item["threads"]))
            elif event == "stage":
                stage = {key: value for key, value in item.items() if key != "event"}
                self.live_stages.append(stage)
                message = self.stage_label(stage)
                self.status_text.set(message)
                self.diagnostics.append(message)
            elif event in ("finished", "error"):
                self.status = item.get("status", 'Solver stopped')
                if event == "error":
                    self.status_text.set(item["message"])
                    self.diagnostics.append(item["message"])
            elif event == "exited":
                self.finish(item["code"])
                rendered = False
        if rendered:
            self.display_trace(live=True)
            self.progress["value"] = min(1., self.live_rows[-1][0] / self.duration)
        self.poll_timer = self.root.after(45, self.poll)

    def finish(self, code):
        elapsed = time.monotonic() - self.run_started
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()
        self.process = None
        if self.live_rows:
            self.data = Results(self.run_project, np.asarray(self.live_rows),
                                np.asarray(self.live_poses), self.status or 'Solver stopped', self.live_stages)
            self.replay_times = self.data.rows[:, 0]
        elif self.data is not None:
            self.view.configure_project(self.data.project, initial_pose(self.data.project))
        self.live_rows, self.live_poses, self.live_stages = [], [], []
        self.set_running(False)
        self.display_trace()
        if self.data is not None:
            self.seek(len(self.data.rows)-1)
            self.view.fit()
        self.progress_text.set(tr(self.status) or tr('Solver process exited ({0})').format(code))
        if self.status and self.status != 'Solver stopped':
            self.status_text.set(tr('{0}  ·  Wall time {1:.2f} s').format(tr(self.status), elapsed))
        elif not self.status:
            self.status_text.set(tr('Run did not finish  ·  See Help → Solver log'))
        self.update_tree()

    def set_replay_widgets(self, enabled):
        for widget in (self.play_button, self.previous, self.next, self.slider, self.export_button):
            widget.state(["!disabled"] if enabled else ["disabled"])

    def metric_options(self):
        p = self.run_project if self.process else (self.data.project if self.data else self.project)
        control, mode = p["test"]["control"], p["test"]["mode"]
        metrics = METRICS.copy()
        if not self.process and self.data:
            metrics = {index: value for index, value in metrics.items() if index < self.data.rows.shape[1]}
        if "program" not in p and control in ("displacement", "angle"):
            metrics[5 if control == "displacement" else 6] = (
                tr('Actuator force') if control == "displacement" else tr('Actuator moment'),
                "N" if control == "displacement" else "N·m")
        metrics = {index: (tr(label), unit) for index, (label, unit) in metrics.items()}
        self.metric_table = metrics
        choices = [tr("Time"), tr("Load response")]
        if "program" in p:
            choices = [tr("Time"), *(tr(METRICS[index][0]) for index in (2, 3, 4))]
        self.x_menu["values"] = choices
        if self.x_menu.get() not in choices:
            self.x_menu.current(0)
        labels = [label for label, _ in metrics.values()]
        default = {"displacement": 5, "angle": 6, "force": (2 if mode == "stretch" else 3),
                   "moment": 4}[control]
        current = self.y_menu.get()
        self.y_menu["values"] = labels
        if current not in labels or getattr(self, "last_curve", None) != (mode, control, "program" in p):
            self.y_menu.set(metrics[default][0])
        self.last_curve = mode, control, "program" in p
        self.plot_settings()

    def plot_settings(self, _=None):
        for index, (label, unit) in self.metric_table.items():
            if label == self.y_menu.get():
                self.plot.y_column = index
                self.plot.y_label = label + (f" ({unit})" if unit else "")
                break
        choice = self.x_menu.get()
        response = {tr(METRICS[index][0]): index for index in (2, 3, 4)}
        self.plot.x_column = response.get(choice, 1 if choice == tr("Load response") else 0)
        if self.plot.x_column == 0:
            self.plot.x_label = tr("Time (s)")
        elif self.plot.x_column == 1:
            p = self.run_project if self.process else (self.data.project if self.data else self.project)
            test = p["test"]
            label, unit = CONTROLS[test["mode"]][test["control"]]
            self.plot.x_label = tr('Command · {0} ({1})').format(tr(label), unit)
        else:
            label, unit = METRICS[self.plot.x_column]
            self.plot.x_label = f"{tr(label)} ({unit})"
        self.plot.schedule()

    def display_trace(self, live=False):
        if live:
            self.view.set_states(np.asarray(self.live_poses[-1]))
            self.render_telemetry(self.live_rows[-1], self.duration)
            now = time.monotonic()
            if self.paused or now-self.last_chart_refresh >= .1:
                self.last_chart_refresh = now
                self.plot.rows = np.asarray(self.live_rows)
                self.plot.index = len(self.live_rows)-1
                self.plot.schedule()
            return
        self.metric_options()
        rows = self.data.rows if self.data else None
        self.plot.rows = rows
        if rows is not None:
            self.slider.configure(to=max(1, len(rows)-1))
        else:
            self.sample_label.set("— / — s")
            self.sample_values.set("")
        self.set_replay_widgets(rows is not None)
        self.plot.schedule()

    def stage_label(self, stage):
        text = tr("Step {0} · {1}").format(stage["step"], stage["phase"])
        if stage["cycles"] > 1:
            text += tr(" · Cycle {0}/{1}").format(stage["cycle"], stage["cycles"])
        return text

    def render_telemetry(self, row, total):
        self.sample_label.set(f"{row[0]:.3f} / {total:.3f} s")
        p = self.run_project if self.process else (self.data.project if self.data else self.project)
        control, mode = p["test"]["control"], p["test"]["mode"]
        phase = ""
        if "program" in p:
            stages = self.live_stages if self.process else self.data.stages
            stage = result_stage(stages, row[0])
            if stage:
                control, mode = stage["control"], stage["mode"]
                phase = self.stage_label(stage)
        if phase:
            self.program_position.configure(text=phase)
            if not self.program_position.winfo_manager():
                self.program_position.pack(fill="x", before=self.timeline)
        else:
            self.program_position.pack_forget()
        if mode == "stretch":
            value = f"{row[2]:.4g} mm   ·   {row[5]:.4g} N"
        elif control == "force":
            value = f"{row[3]:.4g} mm   ·   {row[5]:.4g} N"
        else:
            value = f"{row[4]:.4g}°   ·   {row[6]:.4g} N·m"
        self.sample_values.set(value)

    def change_view(self, _=None):
        if self.viewport_mode.get() == tr('Results'):
            if self.process:
                return
            if self.data:
                self.view.configure_project(self.data.project, initial_pose(self.data.project))
                self.seek(self.index)
                self.view.fit()
                return
        if self.process:
            self.viewport_mode.set(tr('Results'))
            return
        self.viewport_mode.set(tr('Model'))
        self.view.configure_project(self.project, initial_pose(self.project))

    def slider_seek(self, value):
        if not self.drag_sync:
            self.set_playing(False)
            self.seek(round(float(value)), sync=False)

    def seek(self, index, sync=True):
        if self.data is None or self.process:
            return
        rows = self.data.rows
        self.index = max(0, min(len(rows)-1, index))
        if self.viewport_mode.get() == tr('Model'):
            self.viewport_mode.set(tr('Results'))
            self.view.configure_project(self.data.project, initial_pose(self.data.project))
        self.view.set_states(self.data.poses[self.index])
        self.plot.index = self.index
        self.plot.schedule()
        self.render_telemetry(rows[self.index], rows[-1, 0])
        if sync:
            self.drag_sync = True
            self.slider.set(self.index)
            self.drag_sync = False

    def set_playing(self, state):
        self.playing = state
        self.play_button.configure(text=tr('❚❚ Pause') if state else tr('▶ Play'))

    def update_play_speed(self, _):
        if self.playing and self.data:
            self.play_started = time.monotonic()
            self.play_origin = self.data.rows[self.index, 0]

    def replay(self):
        if self.data is None or self.process:
            return
        if self.playing:
            self.set_playing(False)
            return
        if self.index == len(self.data.rows)-1:
            self.seek(0)
        self.set_playing(True)
        self.update_play_speed(None)
        self.replay_step()

    def replay_step(self):
        if not self.playing:
            return
        clock = self.play_origin + (time.monotonic()-self.play_started) * float(self.speed.get()[:-1])
        frame = int(np.searchsorted(self.replay_times, clock, side="right") - 1)
        if frame != self.index:
            self.seek(frame)
        if clock >= self.replay_times[-1]:
            self.set_playing(False)
        else:
            self.root.after(34, self.replay_step)

    def toggle_reference(self):
        self.view.show_reference = not self.view.show_reference
        self.view.schedule()

    def toggle_nodes(self):
        self.view.show_nodes = not self.view.show_nodes
        self.view.schedule()

    def help(self):
        messagebox.showinfo(
            tr('Controls'), tr('Open a .chrono.json project or pick an example.\nChoose Tension, Torsion or Bending, then set the target, timing and gravity.\nF5 runs the solver. F6 pauses or resumes. You can export samples after stopping.\n\nLeft-drag to orbit, right-drag to pan, scroll to zoom, and press Home to fit.\nClick the curve or use the time slider to inspect a pose.\nNPZ saves settings and a trajectory. CSV exports the response with units.'), parent=self.root)

    def show_log(self):
        dialog = tk.Toplevel(self.root)
        dialog.title(tr('Chrono solver log'))
        dialog.geometry("760x340")
        log = tk.Text(dialog, bg=FIELD, fg=INK, wrap="word", padx=11, pady=10)
        log.pack(expand=True, fill="both")
        log.insert("1.0", "\n".join(self.diagnostics) or self.status_text.get())
        log.configure(state="disabled")

    def alert(self, title, error):
        messagebox.showerror(title, str(error), parent=self.root)

    def close(self):
        if self.study_window and self.study_window.runner:
            self.study_window.close()
            self.study_window.lift()
            return
        if self.process:
            if not messagebox.askyesno(tr('End run'), tr('Stop the current run and quit?'), parent=self.root):
                return
            self.process.terminate()
        elif not self.allow_switch():
            return
        self.root.destroy()


def main(path=None):
    root = tk.Tk(className="ChronoTestBench")
    Workbench(root, path)
    root.mainloop()
