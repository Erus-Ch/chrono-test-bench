# Chrono Test Bench

Chrono Test Bench is a native desktop application for tension, torsion, and bending simulations of a rectangular cantilever. It uses Project Chrono for finite-element dynamics, Tk for the desktop interface and Matplotlib for response plots. The app is independently maintained.

## Install

The installation below targets Linux x86-64 and Apple Silicon macOS (arm64) with Python 3.12 and PyChrono 9.0.1. Use a native arm64 Conda or Miniforge installation on Apple Silicon. The published Conda setup uses Project Chrono's arm64 build on macOS. An Intel Mac would need a separately built PyChrono solver.

1. Download `environment.yml` from this repository and the wheel from [GitHub Releases](https://github.com/Erus-Ch/chrono-test-bench/releases).
2. In the directory containing both files, run:

   ```sh
   conda env create -f environment.yml
   conda activate chrono-test-bench
   python -m pip install ./chrono_test_bench-0.3.0-py3-none-any.whl
   chrono-test-bench
   ```

To install from a local clone, run `python -m pip install .` in that environment. PyChrono is distributed separately. [PyChrono installation guide](https://api.projectchrono.org/9.0.0/pychrono_installation.html)

On macOS, launch from Terminal in the desktop session. This opens a native Tk window. Use Command for the file shortcuts and a two-finger click or Control-click to pan the 3D view.

## Run a test

Choose a rectangular-beam example from **Examples** or open a `.chrono.json` project. Change the loading target, ramp and hold durations, time step, or gravity in **Load case**. **Specimen** controls the beam dimensions, section material, and mesh. **Settings** changes the interface language and CPU thread count. You can also set the thread count for the current project in **Solver**.

| Test | Controls |
| --- | --- |
| Tension | Axial displacement or force |
| Torsion | End rotation or torque, with fixed initial span or axial force control |
| Bending | End rotation, bending moment, or transverse force in XY or XZ |

Use **Run** (F5) to solve, **Pause** (F6) to pause or resume, and **Stop** to retain the samples collected so far. Drag the 3D view to orbit, right-drag to pan, scroll to zoom, or press Home to fit. The timeline and curve cursor select the same result frame. Save the project for repeat runs. Export NPZ for replay and CSV for analysis.

In **Axes…**, the horizontal and vertical axes each have **Linear** and **Log** scales and an **Auto** or **Manual** range. Enter manual limits in the displayed units. **Reset axes** restores the defaults, then **Apply** updates the plot. A log axis skips nonpositive points and leaves gaps where they occur. The same controls are available on parameter-study overlays. [Matplotlib log scales](https://matplotlib.org/stable/gallery/scales/log_demo.html)

## Load programs

Use **Load case → Create Program…** to edit a table of ramp and hold steps. Each ramp has a duration, load mode, control and target. A hold continues the preceding drive and boundary conditions. **Repeat Block** runs the selected consecutive steps for the specified total number of cycles. Steps outside that range execute once.

The whole program runs in one Chrono system with continuous simulation time and specimen state. Within a fixture setup, motion targets use the same reference. When the fixture changes, the current pose is its reference. **Examples → Rectangular beam · Cyclic torsion** sets a small tensile extension before three forward and reverse twisting cycles.

Project files store the step table. Replay identifies the step and cycle, and the program's CSV adds a per-row command unit. Program plots use time, displacement or measured rotation as the horizontal axis. Mesh, time step and material sweeps are available for programs. Program targets and concurrent axial forces are set in the table.

The 3D beam view uses an antialiased surface. Replay updates the chart cursor independently of the curve, and live curve redraws run at up to 10 Hz while the solver retains the requested samples.

## Parameter studies

- **Study…** takes a snapshot of the current project. In **Parameter sweep**, choose one or two parameters and enter comma-separated values. Two parameters generate every combination. The CPU budget is shared by all active cases. For example, a budget of 6 and 2 threads per case runs up to 3 cases at once.
- Use **Examples → Cantilever convergence · 3 × 3** to set up a 0.5 N transverse-force test with 10, 20 and 40 elements and nominal steps of 1, 0.5 and 0.25 ms. **Studies → New convergence study…** uses your current project with editable mesh sizes and time steps.
- **Run study** creates a dedicated results folder under the folder you choose. Use Ctrl or Shift in the case table to choose curves. Plot responses against time, command, displacement or rotation. In convergence mode, **Difference from finest** subtracts the finest case on the time axis by interpolating it at each selected case's output times.
- **Final value** reports the signed last sample. **Sampled peak |value|** reports the largest absolute value among saved samples. **Finest Δ %** compares with the finest mesh and smallest step, **Mesh Δ %** with the next finer mesh at the same step, and **Step Δ %** with the next smaller step at the same mesh. The denominator is the absolute value of the corresponding reference. If it is zero, the percentage is blank and the absolute difference is available in CSV.
- **Stop after active cases** cancels queued cases and lets active solvers finish. **Resume / Retry** continues queued work and reruns failed, cancelled or warning cases. Open the folder's `study.json` to resume or compare existing curves. Select one row and choose **Open selected case** to inspect its 3D trajectory.

Each study keeps a project snapshot, per-case solver logs and NPZ trajectories, and a `summary.csv`. Convergence studies also include `convergence.csv` with absolute and relative differences for each metric. A missing or flagged reference leaves the corresponding comparison blank. The finest run is a numerical reference for this test.

## Command line

The same solver can run from a shell without a display. Here is a complete example:

```sh
chrono-test-bench example bend beam.chrono.json
chrono-test-bench run beam.chrono.json --output beam.npz --csv beam.csv
chrono-test-bench gui beam.npz
```

The example command also accepts `stretch`, `twist` and `cycle`. The CPU thread count and all load settings travel with the project and the NPZ export.

```sh
chrono-test-bench sweep beam.chrono.json --param test.target=10,15,20 --output angle-sweep --cpu-budget 2
chrono-test-bench converge --mesh 10,20,40 --dt-ms 1,0.5,0.25 --output cantilever-3x3 --cpu-budget 2
chrono-test-bench gui cantilever-3x3/study.json
# To resume an interrupted or partially failed study:
chrono-test-bench resume cantilever-3x3
```

The `converge` command uses the generic transverse-force cantilever when no project is supplied. The program returns a nonzero status for an incomplete study so it can be used in scripts.

## Model and results

The specimen is an elastic rectangular section modeled with 3D corotational Euler–Bernoulli elements and a fixed root. The two integration options are linearized implicit Euler and HHT with automatic substeps. Gravity and load or motion commands use a smooth ramp, followed by a hold. The plotted drive force or moment is the actuator reaction under prescribed motion and the applied value under load control. [Chrono FEA elements](https://api.projectchrono.org/9.0.0/manual_fea_elements.html)

The thread setting is passed to Chrono and Eigen. Speed depends on the model size and on which parts of the solver can run in parallel. [Chrono threading API](https://api.projectchrono.org/9.0.0/classchrono_1_1_ch_system.html)

Version 0.2 adds the reaction measured at the fixed root, projected onto the specimen axes. These channels are distinct from the applied force or moment. Version 0.1 NPZ files remain readable. [Chrono reaction wrench API](https://api.projectchrono.org/9.0.0/classchrono_1_1_ch_link.html)

The supported geometry in this release is a parameterized rectangular beam. Use the beam length, section and material settings to build a model. The 3D beam surface visualizes the finite-element solution. Under sufficiently large deformations, parts of that surface can cross because the model enforces beam and fixture constraints without beam self-contact. Projects use `.chrono.json`, and portable replay files use NPZ. STEP, STL and arbitrary multibody assemblies require a separate importer.

## Run the checks

In the Conda environment, install the application and run:

```sh
python -m unittest discover -s tests -v
```

The checks cover file round trips, invalid input, installed command behavior, sweep planning and retry, comparison references, and solver checks for all three loading modes and cyclic programs. Solver checks are skipped when PyChrono is unavailable. Set `CHRONO_GUI_TEST=1` in a desktop session to include the native-window, worker and playback check. The [v0.2 cantilever verification](docs/validation-v0.2.0.md) records the complete 3 × 3 outcome.
