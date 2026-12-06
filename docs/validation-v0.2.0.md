# Generic cantilever verification

The nine cases ran locally on Linux x86-64 with Python 3.12 and PyChrono 9.0.1. The elastic rectangular cantilever was 300 × 12 × 8 mm with Young's modulus 2.4 GPa. All cases used 0.5 N transverse tip force, a 0.8 s ramp, a 0.4 s hold, 50 Hz result sampling, and gravity off. The integrator was linearized implicit Euler.

The run used one thread per case and a total budget of two. Based on earlier local 20-element and 80-element tests with the same engine, the pre-run estimate was 6–30 s for the grid. The measured wall time was 4.79 s and all nine cases completed.

```sh
chrono-test-bench converge --mesh 10,20,40 --dt-ms 1,0.5,0.25 --output cantilever-3x3 --cpu-budget 2
```

| Elements | Step (ms) | Final tip displacement (mm) | Final root transverse reaction (N) |
| --: | --: | --: | --: |
| 10 | 1.00 | 3.661550005 | −0.500000000 |
| 10 | 0.50 | 3.661550005 | −0.500000000 |
| 10 | 0.25 | 3.661550005 | −0.500000000 |
| 20 | 1.00 | 3.661548773 | −0.500000000 |
| 20 | 0.50 | 3.661548773 | −0.500000000 |
| 20 | 0.25 | 3.661548773 | −0.500000000 |
| 40 | 1.00 | 3.661548466 | −0.500000000 |
| 40 | 0.50 | 3.661548466 | −0.500000000 |
| 40 | 0.25 | 3.661548466 | −0.500000000 |

The largest final displacement deviation from the finest case was 1.54 × 10⁻⁶ mm, or 0.000042%. The largest relative deviation of the sampled displacement peak was 0.00068%, and that of the sampled root reaction peak was 0.00046%. These differences describe this load case at the saved output times. The analytical small-deflection tip estimate, F L³/(3 E I), is 3.6621 mm.

The release carries the generic study manifest, CSV tables and nine NPZ files. Unzip the verification download and open `cantilever-3x3/study.json` through **Studies → Open study…**.
