"""Native step-table editor for a Chrono loading program."""
import copy
import tkinter as tk
from tkinter import ttk

from .i18n import tr
from .program import make_program, program_schedule
from .project import CONTROLS, MODES, default_test, validate_project


class ProgramEditor:
    def __init__(self, parent, project, apply):
        self.project, self.apply = project, apply
        self.program = copy.deepcopy(project["program"] if "program" in project else make_program(project))
        self.steps = self.program["steps"]
        self.window = window = tk.Toplevel(parent)
        window.transient(parent)
        window.title(tr("Load Program"))
        window.minsize(715, 420)
        window.geometry("855x495")
        content = ttk.Frame(window, padding=12)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=1)
        content.rowconfigure(1, weight=1)

        actions = ttk.Frame(content)
        actions.grid(row=0, column=0, sticky="ew", pady=(0, 7))
        self.selection_buttons = []
        for name, action in (
            ("Add Step…", lambda: self.edit(None)), ("Edit…", self.edit_selected),
            ("Duplicate", self.duplicate), ("Remove", self.remove),
            ("Move Up", lambda: self.move(-1)), ("Move Down", lambda: self.move(1))
        ):
            button = ttk.Button(actions, text=tr(name), command=action)
            button.pack(side="left", padx=(0, 4))
            if name != "Add Step…":
                self.selection_buttons.append(button)

        grid = ttk.Frame(content)
        grid.grid(row=1, column=0, sticky="nsew")
        columns = ("no", "name", "type", "mode", "control", "target", "duration")
        self.table = ttk.Treeview(grid, columns=columns, show="headings", selectmode="browse", height=9)
        for key, label, width in zip(columns, ("Step", "Name", "Type", "Mode", "Control", "Target", "Time (s)"),
                                     (47, 166, 61, 78, 148, 83, 67)):
            self.table.heading(key, text=tr(label))
            self.table.column(key, width=width, minwidth=width-10, stretch=key in ("name", "control"),
                              anchor="e" if key in ("no", "target", "duration") else "w")
        self.table.tag_configure("repeat", background="#edf4fa")
        scrollbar = ttk.Scrollbar(grid, orient="vertical", command=self.table.yview)
        scrollbar.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.update_buttons)
        self.table.bind("<Double-1>", lambda event: self.edit_selected() if self.table.identify_row(event.y) else None)
        self.table.bind("<Return>", lambda _: self.edit_selected())

        repeat = ttk.LabelFrame(content, text=tr("Repeat Block"), padding=(10, 7))
        repeat.grid(row=2, column=0, sticky="ew", pady=(10, 4))
        saved = self.program.get("repeat", {})
        self.repeat = tk.BooleanVar(value=bool(saved))
        ttk.Checkbutton(repeat, text=tr("Enable repeat"), variable=self.repeat,
                        command=self.update_repeat).pack(side="left", padx=(0, 15))
        self.repeat_fields = {}
        for key, label, value in (("first", "From step", 1), ("last", "Through step", len(self.steps)),
                                  ("count", "Total cycles", 2)):
            var = tk.StringVar(value=f"{saved.get(key, value):g}")
            ttk.Label(repeat, text=tr(label)).pack(side="left", padx=(0, 4))
            spin = ttk.Spinbox(repeat, from_=2 if key == "count" else 1,
                               to=1000 if key == "count" else len(self.steps),
                               textvariable=var, width=6)
            spin.pack(side="left", padx=(0, 13))
            var.trace_add("write", self.update_repeat)
            self.repeat_fields[key] = var, spin
        ttk.Label(content, text=tr("Ramps use absolute targets within one fixture setup. "
                                   "When the fixture changes, motion starts from the current pose."),
                  wraplength=660, justify="left").grid(row=3, column=0, sticky="w", pady=(3, 0))
        self.summary = tk.StringVar()
        ttk.Label(content, textvariable=self.summary).grid(row=4, column=0, sticky="w", pady=(5, 0))
        self.error = tk.StringVar()
        ttk.Label(content, textvariable=self.error, foreground="#9d3641", wraplength=660
                  ).grid(row=5, column=0, sticky="w", pady=(2, 0))
        buttons = ttk.Frame(content)
        buttons.grid(row=6, column=0, sticky="ew", pady=(7, 0))
        ttk.Button(buttons, text=tr("Apply"), style="Accent.TButton", command=self.commit).pack(side="right")
        ttk.Button(buttons, text=tr("Cancel"), command=window.destroy).pack(side="right", padx=5)
        window.bind("<Escape>", lambda _: window.destroy())
        self.refresh(0)
        self.center(window, parent)
        window.grab_set()

    @staticmethod
    def center(window, parent):
        window.update_idletasks()
        x = max(0, parent.winfo_rootx() + (parent.winfo_width()-window.winfo_width())//2)
        y = max(0, parent.winfo_rooty() + (parent.winfo_height()-window.winfo_height())//2)
        window.geometry(f"+{x}+{y}")

    def selected(self):
        selection = self.table.selection()
        return self.table.index(selection[0]) if selection else None

    def refresh(self, selected=None):
        self.table.delete(*self.table.get_children())
        for index, step in enumerate(self.steps, 1):
            mode = control = target = "—"
            if step["transition"] == "ramp":
                mode = tr(MODES[step["mode"]])
                control, unit = CONTROLS[step["mode"]][step["control"]]
                control, target = tr(control), f"{step['target']:g} {unit}"
            self.table.insert("", "end", iid=str(index),
                              values=(index, step["name"], tr(step["transition"].capitalize()),
                                      mode, control, target, f"{step['duration_s']:g}"))
        if selected is not None and self.steps:
            iid = str(min(selected+1, len(self.steps)))
            self.table.selection_set(iid)
            self.table.see(iid)
        for key in ("first", "last"):
            self.repeat_fields[key][1].configure(to=max(1, len(self.steps)))
        self.update_buttons()
        self.update_repeat()

    def update_buttons(self, _=None):
        index = self.selected()
        enabled = index is not None
        states = (enabled, enabled and len(self.steps) < 200, enabled,
                  enabled and index > 0, enabled and index+1 < len(self.steps))
        for button, allowed in zip(self.selection_buttons, states):
            button.state(["!disabled" if allowed else "disabled"])

    def configured_program(self):
        program = {"steps": self.steps}
        if self.repeat.get():
            try:
                program["repeat"] = {key: int(var.get()) for key, (var, _) in self.repeat_fields.items()}
            except ValueError as error:
                raise ValueError(tr("Enter whole numbers for the repeat block.")) from error
        return program

    def update_repeat(self, *_):
        self.error.set("")
        for _, spin in self.repeat_fields.values():
            spin.state(["!disabled" if self.repeat.get() else "disabled"])
        repeat = {}
        try:
            program = self.configured_program()
            repeat = program.get("repeat", {})
            self.project["program"] = program
            validate_project(self.project)
            schedule = program_schedule(program)
            self.summary.set(tr("{0} scheduled steps · Duration {1:.6g} s").format(len(schedule), schedule[-1].end))
        except ValueError as error:
            self.summary.set("")
            self.error.set(str(error))
        for number in self.table.get_children():
            marked = repeat and repeat["first"] <= int(number) <= repeat["last"]
            self.table.item(number, tags=("repeat",) if marked else ())

    def commit(self):
        try:
            self.project["program"] = self.configured_program()
            validate_project(self.project)
        except ValueError as error:
            self.error.set(str(error))
            return
        self.apply(self.project)
        self.window.destroy()

    def edit_selected(self):
        index = self.selected()
        if index is not None:
            self.edit(index)

    def duplicate(self):
        index = self.selected()
        self.steps.insert(index+1, self.steps[index].copy())
        self.refresh(index+1)

    def remove(self):
        index = self.selected()
        self.steps.pop(index)
        self.refresh(index)

    def move(self, offset):
        index = self.selected()
        other = index+offset
        self.steps[index], self.steps[other] = self.steps[other], self.steps[index]
        self.refresh(other)

    def edit(self, index):
        if index is None and len(self.steps) >= 200:
            self.error.set(tr("Enter between 1 and 200 program steps."))
            return
        anchor = self.selected()
        position = index if index is not None else len(self.steps) if anchor is None else anchor+1
        source = self.steps[index] if index is not None else {}
        fallback = next((step for step in reversed(self.steps[:position]) if step["transition"] == "ramp"),
                        self.project["test"])
        drive = fallback | source
        window = tk.Toplevel(self.window)
        window.title(tr("Edit Step" if index is not None else "Add Step"))
        window.transient(self.window)
        window.resizable(False, False)
        content = ttk.Frame(window, padding=14)
        content.pack(fill="both", expand=True)
        content.columnconfigure(1, weight=1)
        fields = {}

        def field(key, label, value, options=()):
            row = len(fields)
            var = tk.StringVar(value=value)
            ttk.Label(content, text=tr(label)).grid(row=row, column=0, sticky="w", padx=(0, 14), pady=3)
            if options:
                widget = ttk.Combobox(content, textvariable=var, values=options, state="readonly", width=26)
            else:
                widget = ttk.Entry(content, textvariable=var, width=26)
            widget.grid(row=row, column=1, sticky="ew", pady=3)
            fields[key] = var, widget

        modes = {key: tr(label) for key, label in MODES.items()}
        types = {key: tr(key.capitalize()) for key in ("ramp", "hold")}
        axial = {"fixed": tr("Fixed at step entry"), "force": tr("Axial force control")}
        field("name", "Name", source.get("name", tr("Step {0}").format(len(self.steps)+1)))
        field("duration_s", "Duration (s)", f"{source.get('duration_s', .2):g}")
        field("transition", "Type", types[source.get("transition", "ramp")], tuple(types.values()))
        field("mode", "Mode", modes[drive["mode"]], tuple(modes.values()))
        field("control", "Control", tr(CONTROLS[drive["mode"]][drive["control"]][0]), ("",))
        field("target", "Target", f"{drive['target']:g}")
        unit = ttk.Label(content)
        unit.grid(row=5, column=2, sticky="w", padx=(6, 0))
        field("axial", "Axial constraint", axial[drive["axial"]], tuple(axial.values()))
        field("preload_N", "Concurrent axial force (N)", f"{drive['preload_N']:g}")
        field("bend_plane", "Bending plane", drive["bend_plane"], ("XZ", "XY"))
        error = tk.StringVar()
        ttk.Label(content, textvariable=error, foreground="#9d3641", wraplength=390).grid(
            row=9, column=0, columnspan=3, sticky="w")

        def value(key):
            return fields[key][0].get()

        def choice(key, mapping):
            return next(k for k, caption in mapping.items() if caption == value(key))

        def controls(mode):
            return {key: tr(caption) for key, (caption, _) in CONTROLS[mode].items()}

        def refresh(*_):
            mode = choice("mode", modes)
            options = controls(mode)
            fields["control"][1].configure(values=list(options.values()))
            if value("control") not in options.values():
                fields["control"][0].set(next(iter(options.values())))
            unit.configure(text=CONTROLS[mode][choice("control", options)][1])
            ramp = value("transition") == types["ramp"]
            enabled = {
                "mode": ramp, "control": ramp, "target": ramp, "bend_plane": ramp and mode == "bend",
                "axial": ramp and mode == "twist",
                "preload_N": ramp and (mode == "bend" or mode == "twist" and value("axial") == axial["force"]),
            }
            for key, state in enabled.items():
                fields[key][1].state(["!disabled" if state else "disabled"])

        def close():
            window.destroy()
            self.window.grab_set()

        def save():
            try:
                step = dict(name=value("name").strip(), duration_s=float(value("duration_s")),
                            transition=choice("transition", types))
                if step["transition"] == "ramp":
                    mode = choice("mode", modes)
                    step.update(mode=mode, control=choice("control", controls(mode)),
                                target=float(value("target")), axial=choice("axial", axial),
                                preload_N=float(value("preload_N")) if fields["preload_N"][1].instate(
                                    ["!disabled"]) else 0., bend_plane=value("bend_plane"))
            except ValueError:
                error.set(tr("Enter numeric values for the duration and targets."))
                return
            if index is None:
                self.steps.insert(position, step)
            else:
                self.steps[index] = step
            self.refresh(position)
            close()

        buttons = ttk.Frame(content)
        buttons.grid(row=10, column=0, columnspan=3, sticky="e", pady=(9, 0))
        ttk.Button(buttons, text=tr("Cancel"), command=close).pack(side="left", padx=(0, 5))
        ttk.Button(buttons, text=tr("OK"), command=save, style="Accent.TButton").pack(side="left")
        for key in ("mode", "transition", "control", "axial"):
            fields[key][1].bind("<<ComboboxSelected>>", refresh)
        window.bind("<Escape>", lambda _: close())
        window.bind("<Return>", lambda _: save())
        window.protocol("WM_DELETE_WINDOW", close)
        refresh()
        self.center(window, self.window)
        window.grab_set()
        fields["name"][1].focus_set()
