# Chrono Test Bench

Chrono Test Bench is a native desktop application for tension, torsion, and bending simulations of a rectangular cantilever. It uses Project Chrono for finite-element dynamics and Tk for the desktop interface. The app is independently maintained.

## Install

The release was verified on Linux x86-64 with Python 3.12 and PyChrono 9.0.1. Conda installs the native solver and Tk. The wheel installs the application.

1. Download `environment.yml` from this repository and the wheel from [GitHub Releases](https://github.com/Erus-Ch/chrono-test-bench/releases).
2. In the directory containing both files, run:

   ```sh
   conda env create -f environment.yml
   conda activate chrono-test-bench
   python -m pip install ./chrono_test_bench-0.1.0-py3-none-any.whl
   chrono-test-bench
   ```

To install from a local clone, run `python -m pip install .` in that environment. PyChrono is distributed separately. [PyChrono installation guide](https://api.projectchrono.org/9.0.0/pychrono_installation.html)

## Run a test

Choose a rectangular-beam example from **Examples** or open a `.chrono.json` project. Change the loading target, ramp and hold durations, time step, or gravity in **Load case**. **Specimen** controls the beam dimensions, section material, and mesh. **Settings** changes the interface language and CPU thread count. You can also set the thread count for the current project in **Solver**.

| Test | Controls |
| --- | --- |
| Tension | Axial displacement or force |
| Torsion | End rotation or torque, with fixed initial span or axial force control |
| Bending | End rotation, bending moment, or transverse force in XY or XZ |

Use **Run** (F5) to solve, **Pause** (F6) to pause or resume, and **Stop** to retain the samples collected so far. Drag the 3D view to orbit, right-drag to pan, scroll to zoom, or press Home to fit. The timeline and curve cursor select the same result frame. Save the project for repeat runs. Export NPZ for replay and CSV for analysis.

## Command line

The same solver can run from a shell without a display. Here is a complete example:

```sh
chrono-test-bench example bend beam.chrono.json
chrono-test-bench run beam.chrono.json --output beam.npz --csv beam.csv
chrono-test-bench gui beam.npz
```

The example command also accepts `stretch` and `twist`. The CPU thread count and all load settings travel with the project and the NPZ export.

## Model and results

The specimen is an elastic rectangular section modeled with 3D corotational Euler–Bernoulli elements and a fixed root. The two integration options are linearized implicit Euler and HHT with automatic substeps. Gravity and load or motion commands use a smooth ramp, followed by a hold. The plotted drive force or moment is the actuator reaction under prescribed motion and the applied value under load control. [Chrono FEA elements](https://api.projectchrono.org/9.0.0/manual_fea_elements.html)

The thread setting is passed to Chrono and Eigen. Speed depends on the model size and on which parts of the solver can run in parallel. [Chrono threading API](https://api.projectchrono.org/9.0.0/classchrono_1_1_ch_system.html)

The supported geometry in this release is a parameterized rectangular beam. Use the beam length, section and material settings to build a model. Projects use `.chrono.json`, and portable replay files use NPZ. STEP, STL and arbitrary multibody assemblies require a separate importer.

## Run the checks

In the Conda environment, install the application and run:

```sh
python -m unittest discover -s tests -v
```

The checks cover file round trips, invalid input, installed command behavior, and solver comparisons for all three loading modes. Solver checks are skipped when PyChrono is unavailable.
