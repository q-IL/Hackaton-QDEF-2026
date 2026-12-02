# Virtual Magnetic Sensor Testbed (`Simulator/`)

*[Lire en français](README_fr.md)*

**Hackathon Quantique Défense (Adopt AI, Grand Palais, Dec 2–4, 2026)**

A modular Python physics testbed for simulating a **100 × 100 m** magnetic environment (Earth field + geological background + diurnal drift + buried landmines & metallic clutter), a **drone flight platform** (rotations, boom lever arm, motor/ESC interference), and **pluggable magnetometers** (teammates' custom sensor models benchmarked against reference Atomic OPM and 3-axis Fluxgate models).

---

## Table of Contents

1. [Big Picture: How the Simulator Works](#1-big-picture-how-the-simulator-works)
2. [Understanding This Multi-File Python Project](#2-understanding-this-multi-file-python-project)
3. [File-by-File Map](#3-file-by-file-map)
4. [First-Time Setup & Running Tests](#4-first-time-setup--running-tests)
5. [Physics & Engineering Conventions (Team Contract)](#5-physics--engineering-conventions-team-contract)
6. [How to Run the Plots & Demos](#6-how-to-run-the-plots--demos)
7. [Guide for Teammates: Plugging In Your Sensor](#7-guide-for-teammates-plugging-in-your-sensor)
8. [Guide for Calibration, Compensation & Detection Teams](#8-guide-for-calibration-compensation--detection-teams)
9. [Working With Real Datasets (Pawnee Site 2 & USGS)](#9-working-with-real-datasets-pawnee-site-2--usgs)
10. [Troubleshooting & Git Workflow Tips](#10-troubleshooting--git-workflow-tips)

---

## 1. Big Picture: How the Simulator Works

Think of the simulator as a **4-stage physical assembly line**. Each stage is cleanly separated into its own Python file so different people on the team can work in parallel without breaking each other's code:

```text
STAGE 1: Physical World (ENU)         STAGE 2: Drone Platform           STAGE 3: Magnetometers           STAGE 4: Evaluation & Plots
─────────────────────────────         ───────────────────────           ──────────────────────           ───────────────────────────
MagneticEnvironment                   DroneSimulator                    Your Team's Sensors              SensorTestBench / src/viz/
  + UniformEarthField (B0)       ──►    + FlightTrajectory         ──►    (CallableSensor or        ──►    + Error vs ground truth
  + BackgroundFieldSource               + Lever arm offset                 MagneticSensor subclass)        + Benchmark comparison
  + DiurnalDriftSource                  + ENU → Body rotation           Benchmark Reference Sensors        + 2D field & mine maps
  + DipoleCollection                    + Permanent / Induced /           + OPMSensor (QTFM Gen-2)         + Flight time-series plots
    (Mines + Clutter)                     Eddy / ESC current I(t)         + FluxgateSensor (FGM3D)         + Export .npz / .csv
```

**Why this design is powerful:**
- **Stage 1** knows *nothing* about drones, sensors, or plotting. Ask it *"What is the exact 3D magnetic vector $\mathbf{B} = [B_E, B_N, B_U]$ in nT at coordinates $(x, y, z)$ and time $t$?"* and it returns the exact physical ground truth.
- **Stage 2** flies a virtual drone through Stage 1, moves the sensor by the boom lever arm, rotates $\mathbf{B}$ into the tilting drone frame, and adds realistic drone magnetic interference.
- **Stage 3** takes the magnetic field vector $\mathbf{B}$ at each point and passes it into **any sensor program** (your teammates' quantum/classical sensor code, or our built-in benchmark OPM & Fluxgate) to produce realistic sensor readings.
- **Stage 4** compares every sensor against the exact ground truth and against the benchmark sensors.

---

## 2. Understanding This Multi-File Python Project

If this is your first multi-file Python project, here are the 5 concepts that explain everything you see in `Simulator/`:

### 1. Folders with `__init__.py` are Python *packages*
Whenever Python sees an `__init__.py` file inside a folder (like `src/env/__init__.py`), it treats that folder as an importable package. That is why other files can write:
```python
from src.env import MagneticEnvironment, UniformEarthField, SensorTestBench
from src.data_pipeline.loader import load_field, load_ground_truth
```
You don't need to memorize which internal file defines each class — `src/env/__init__.py` re-exports all public classes from one clean place.

### 2. Why we split code into `src/env/`, `src/data_pipeline/`, `src/viz/`, `tests/`, `data/`
- **`src/env/`** = **Pure physics & simulation engine** (NumPy + SciPy only, **never** imports `matplotlib`). Keeping math separate from plotting makes simulations fast, testable, and reusable on headless servers.
- **`src/data_pipeline/`** = **Loading & preparing data** (`.npz` maps, `.csv` mine lists, Pawnee & USGS real datasets). Everyone loads data through `loader.py` so file formats stay consistent.
- **`src/viz/`** = **Plotting scripts** (`matplotlib` lives *only* here).
- **`examples/`** = **Runnable starter scripts** showing teammates how to use the API.
- **`tests/`** = **Automated physics & sanity checks**. Running one command verifies 29 physical and software checks in `< 1 second`.
- **`data/raw/` vs `data/processed/`**:
  - `data/raw/` is **gitignored** (huge raw CSVs/PDFs stay on your computer, never uploaded to GitHub).
  - `data/processed/` is **committed to Git** (compact `.npz`, `.csv`, `.json` files totaling ~3.5 MB so teammates can run everything immediately after `git pull`).

### 3. Running a module (`python -m ...`) vs. running a file directly
In multi-file Python projects, imports like `from src.env import ...` expect Python to know where the `Simulator/` root folder is.
- **Best practice from terminal (inside `Simulator/`):**
  ```powershell
  cd Simulator
  python -m src.viz.plot_scenario --scenario easy --show
  ```
  The `-m` flag tells Python: *"Start from the current folder (`Simulator/`) and run this module inside the package."*
- **Clicking ▶ Run in VS Code:** We also added a small `sys.path` bootstrap at the top of every runnable script (`viz/`, `examples/`, `tests/`, `extract_*.py`), so clicking the ▶ button in VS Code works out of the box too.

### 4. What `pyproject.toml` and `requirements.txt` do
- `requirements.txt` lists the Python packages needed (`numpy`, `scipy`, plus optional `matplotlib`, `ppigrf`, `pytest`).
- `pyproject.toml` is the standard modern Python project configuration file (defines package metadata, optional extras, and `pytest` settings).

### 5. Reproducible randomness (`np.random.default_rng(seed)`)
Instead of global `np.random.seed(...)`, every stochastic function accepts an explicit `rng=np.random.default_rng(seed)` (or `seed=...`). Passing the same seed guarantees the exact same minefield, background geology, and sensor noise every time — essential for fair A/B comparisons between sensors.

---

## 3. File-by-File Map

```text
Simulator/
├── README.md                              # ← You are here
├── .gitignore                             # Keeps raw data, caches & .venv out of Git
├── pyproject.toml                         # Project metadata & pytest config
├── requirements.txt                       # Python dependencies
│
├── data/
│   ├── raw/                               # Gitignored: drop raw USGS/Pawnee CSVs here
│   └── processed/                         # Committed (< 5 MB total): ready-to-use files
│       ├── field_v0_mock.npz              # Baseline 100x100 m Earth + geology map (Paris-Saclay)
│       ├── gt_easy.csv                    # 15 mines + 500 shallow clutter items
│       ├── gt_medium.csv                  # 25 mines + 1,500 shallow clutter items
│       ├── gt_hard.csv                    # 35 mines + 3,000 shallow clutter items
│       ├── mine_catalog.json              # Dipole specs + real Pawnee Site 2 calibration stats
│       ├── pawnee_magnimbus_1m.npz        # Real Pawnee Site 2 QuSpin OPM flight (50 Hz ENU)
│       └── pawnee_magdrone_1m.npz         # Real Pawnee Site 2 SENSYS Fluxgate flight (50 Hz ENU)
│
├── src/
│   ├── env/                               # PURE PHYSICS (zero matplotlib imports)
│   │   ├── __init__.py                    # Public API exports
│   │   ├── constants.py                   # ENU axes, physical constants, site presets (F, I, D)
│   │   ├── world.py                       # FieldSource ABC, MagneticEnvironment, PlaneSample
│   │   ├── earth.py                       # UniformEarthField, BackgroundFieldSource, DiurnalDriftSource
│   │   ├── dipoles.py                     # DipoleCollection, TARGET_CATALOG, generate_scenario()
│   │   ├── platform.py                    # DroneSimulator, DroneMagneticModel, trajectory generators
│   │   ├── sensor_interface.py            # MagneticSensor ABC, CallableSensor, SensorTestBench
│   │   └── sensors.py                     # Benchmark reference sensors (OPMSensor, FluxgateSensor, HybridSensorSuite)
│   │
│   ├── data_pipeline/                     # DATA LOADING & EXTRACTION
│   │   ├── loader.py                      # Single team entrypoint: load_field, load_ground_truth, load_catalog, load_flight
│   │   ├── extract_igrf.py                # Generates field_v0_mock.npz
│   │   ├── generate_scenarios.py          # Generates gt_easy.csv, gt_medium.csv, gt_hard.csv
│   │   ├── extract_pawnee.py              # Parses real Pawnee Site 2 CSVs -> mine_catalog.json & flight .npz
│   │   └── extract_usgs.py                # Processes USGS drone survey CSV -> field_v1_usgs.npz
│   │
│   └── viz/                               # STANDALONE PLOTTING SCRIPTS (matplotlib only here)
│       ├── plot_earth_field.py            # Phase 1: 2D Earth + background geology maps
│       ├── plot_scenario.py               # Phase 2: 2D minefield + clutter anomaly maps
│       └── plot_flight.py                 # Phase 3: 360° hover ellipse & lawn-mower telemetry plots
│
├── examples/
│   └── plug_custom_sensor.py              # Starter script for teammates to plug in their own sensors
│
└── tests/                                 # AUTOMATED VERIFICATION (29 tests)
    ├── test_phase1_earth.py               # Earth field, ENU signs, zero-matplotlib check, <20 ms speed
    ├── test_phase2_dipoles.py             # Exact dipole law (+200/+25 nT), scenarios, USGS & Pawnee
    ├── test_phase3_platform_sensors.py    # 360° hover ellipse, ESC steps, OPM/Fluxgate noise & identity
    └── test_sensor_interface.py           # Teammate plugin interface & benchmark comparison
```

---

## 4. First-Time Setup & Running Tests

### 1. Use Python 3.12 (recommended)
Make sure your terminal / VS Code interpreter is **Python 3.10–3.12** (avoid Python 3.15 pre-releases, which may lack prebuilt wheels for `scipy` or `matplotlib`).

Check your Python version:
```powershell
python --version
```

### 2. Install dependencies
From the `Simulator/` folder:
```powershell
cd Simulator
pip install numpy scipy matplotlib
```
Optional extras:
- `pip install ppigrf` — enables exact IGRF-14 geomagnetic calculations (if not installed, the simulator automatically uses the built-in analytical `(F, I, D)` preset fallback with no error).
- `pip install pytest` — optional test runner (all tests also run with Python's built-in `unittest`).

### 3. Verify everything works
```powershell
cd Simulator
python -m unittest discover -s tests -v
```
You should see **`Ran 29 tests ... OK`** in under 1 second.

---

## 5. Physics & Engineering Conventions (Team Contract)

Every module in `Simulator/` follows these strict rules so teammate code always integrates cleanly:

| Concept | Convention | Details |
| --- | --- | --- |
| **Coordinate frame** | **ENU** (East, North, Up) | `+x` = East `[0, 100] m`, `+y` = North `[0, 100] m`, `+z` = Up (`z = 0` is flat ground). Buried mines sit at `z <= 0`; drone flights sit at `z > 0`. |
| **Units** | SI + nanoteslas | Positions in **`m`**, time in **`s`**, magnetic fields in **`nT`**, dipole moments in **`A·m²`**, angles in **radians** internally. |
| **Vector-first rule** | Always sum 3D vectors | Every `FieldSource.field_at(pos_enu, t)` takes shape `(N, 3)` and returns `(N, 3)` (`[B_E, B_N, B_U]` in `nT`). Never add scalar anomalies; compute `\|\|B\|\|` only at the scalar sensor stage. |
| **Earth field presets** | Paris-Saclay / Pawnee | `paris_saclay`: `\|\|B0\|\| ≈ 48,100 nT`, dip `64.2°` down (`B_N > 0, B_U < 0`), dec `1.8° E`. `pawnee_ok`: `\|\|B0\|\| ≈ 50,200 nT`, dip `64.5°` down. |
| **Dipole physics** | Exact point dipole | $\mathbf{B}(\mathbf{r}) = 100\left(\frac{3(\mathbf{m}\cdot\mathbf{r})\mathbf{r}}{r^5} - \frac{\mathbf{m}}{r^3}\right)$ in `nT` with $r \ge 10^{-3}\text{ m}$. Each mine has induced ($\parallel \hat{\mathbf{b}}_0$) + remanent moment. |
| **Drone body frame** | ZYX Euler `(roll, pitch, yaw)` | `R_ENU_to_body = (R_z(yaw) @ R_y(pitch) @ R_x(roll))^T`. When `roll = pitch = yaw = 0`, body axes align with ENU. |

---

## 6. How to Run the Plots & Demos

All commands below can be run from the repository root **or** from inside `Simulator/`. Add `--show` to open an interactive window, or `--save my_plot.png` to save an image without opening a window.

### Phase 1: Earth + Geological Background Slice
```powershell
# 2x2 anomaly map (||B||, B_E, B_N, B_U) at z = 1.0 m AGL
python Simulator/src/viz/plot_earth_field.py --field v0 --z 1.0 --show

# Same plot with diurnal drift enabled and absolute values (--raw)
python Simulator/src/viz/plot_earth_field.py --field v0 --z 1.0 --diurnal --raw --show
```

### Phase 2: Buried Minefield + Clutter Scenarios
```powershell
# Easy scenario (15 metallic AT/AP mines + 500 shallow clutter) at 1.0 m AGL
python Simulator/src/viz/plot_scenario.py --scenario easy --z 1.0 --show

# Medium scenario at 0.5 m AGL with clutter locations overlaid
python Simulator/src/viz/plot_scenario.py --scenario medium --z 0.5 --show-clutter --show

# Clean mines-only view (hide clutter and geological background)
python Simulator/src/viz/plot_scenario.py --scenario hard --z 0.5 --mines-only --no-bg --show
```

### Phase 3: Drone Flight, Shifted Ellipse & Sensor Telemetry
```powershell
# 360° hover yaw verification: constant ||B_ENU|| vs. Fluxgate shifted ellipse + ESC current step
python Simulator/src/viz/plot_flight.py --mode hover --show

# 20x20 m lawn-mower survey over a Phase 2 minefield (True ||B|| vs. raw OPM vs. raw Fluxgate)
python Simulator/src/viz/plot_flight.py --mode survey --scenario easy --show
```

### Teammate Sensor Plug-in Demo
```powershell
python Simulator/examples/plug_custom_sensor.py
```

---

## 7. Guide for Teammates: Plugging In Your Sensor

If you are programming a **quantum sensor (OPM)**, **fluxgate**, or **hybrid sensor model**, you do **not** need to modify any physics files in `src/env/`.

Your code only needs to do one thing:
> **Input:** a 3D magnetic field vector `b_nt = [Bx, By, Bz]` (in `nT`) at a given point
> **Output:** your sensor's reading (`float` in `nT` for a scalar sensor, or `[Bx_meas, By_meas, Bz_meas]` in `nT` for a 3-axis vector sensor)

### Option A — Plug in a plain Python function (fastest way to start)

```python
import numpy as np
from src.data_pipeline.loader import load_field, load_ground_truth
from src.env import (
    CallableSensor,
    SensorTestBench,
    format_comparison_table,
    generate_lawnmower_trajectory,
)

# 1. Write your sensor function: B [nT] -> reading [nT]
def my_quantum_sensor(b_nt: np.ndarray, rng=None) -> float:
    gen = rng if rng is not None else np.random.default_rng()
    b_mag = float(np.linalg.norm(b_nt))
    # Replace this with your physical sensor model (noise, dead zone, bandwidth, etc.)
    return b_mag + float(gen.normal(0.0, 0.05))

# 2. Build the virtual world (Earth + geology + mines)
env = load_field("v0").to_environment(dipoles=load_ground_truth("easy"))
bench = SensorTestBench(env=env)

# 3. Test at a single 3D point (x, y, z) [m]
single = bench.run_point(my_quantum_sensor, pos_enu=(50.0, 50.0, 1.0), t=0.0)
print("True B_ENU:", single["b_true_enu_nt"], "-> Reading:", single["reading_nt"])

# 4. Wrap and benchmark over a full drone flight against reference OPM & Fluxgate
sensor = CallableSensor(my_quantum_sensor, name="my_opm", output_type="scalar")
traj = generate_lawnmower_trajectory(
    x_bounds=(40.0, 50.0),
    y_bounds=(40.0, 50.0),
    line_spacing_m=2.0,
    altitude_m=1.8,       # with -0.8 m boom -> ~1.0 m sensor AGL
    speed_mps=1.5,
    sample_rate_hz=100.0,
    seed=2026,
)

results = bench.compare(
    [sensor],
    traj,
    frame="enu",             # "enu" = pure external field; "body" = drone tilts + UAV interference
    include_benchmarks=True, # automatically adds quspin_qtfm_gen2 & sensys_fgm3d_75
    seed=42,
)
print(format_comparison_table(results))
```

### Option B — Subclass `MagneticSensor` (best for stateful, noisy, or vectorized models)

```python
import numpy as np
from src.env import MagneticSensor

class TeamFluxgateV1(MagneticSensor):
    def __init__(self, bias_nt=(2.0, -1.5, 1.0)):
        super().__init__(name="team_fluxgate_v1", output_type="vector")
        self.bias = np.asarray(bias_nt, dtype=np.float64)

    # Point-by-point method (automatically works for single points AND flights):
    def read_point(self, b_field_nt: np.ndarray, t: float = 0.0, **context) -> np.ndarray:
        rng = context.get("rng") or np.random.default_rng()
        return b_field_nt + self.bias + rng.normal(0.0, 0.2, size=3)

    # Optional: override read_batch(self, b_fields_nt, t_s=None, **context)
    # if your model uses FFT / 1/f noise / temporal filtering or needs high speed!
```

### Understanding `frame="enu"` vs `frame="body"` and the Comparison Table

- **`frame="enu"` (Pure external field):** Feeds your sensor the exact true field $\mathbf{B}_{\text{ENU}}$ with **no drone interference**. Use this first to debug your sensor's intrinsic physics (noise floor, bias, dead zones, thermal drift).
- **`frame="body"` (Drone-mounted):** Feeds your sensor the rotated field inside the tilting drone body frame **plus** permanent, induced, eddy-current, and motor/ESC interference. Use this to test real-world drone performance and compensation!
- **Reading the table columns:**
  - `RMSE(in) nT`: error between your sensor's reading and the exact field fed into it (measures **pure sensor error**).
  - `RMSE(ENU) nT`: error between your sensor's reading and the true unperturbed external Earth+mine field (includes **drone interference** when `frame="body"`).
  - `Bias nT`: mean offset vs. input field.
  - `NaN %`: dropout percentage (e.g., when an atomic OPM enters its axial dead zone).

### Available optional `context` parameters passed to your sensor
Your `read_point` / `read_batch` (or wrapped function with matching keyword args) automatically receives:
- `t` / `t_s`: timestamp(s) in seconds
- `sample_rate_hz`: sampling rate in Hz (e.g. `250.0`)
- `grad_norm_nt_per_m`: estimated spatial magnetic gradient $|\partial B / \partial z|$ in `nT/m`
- `pos_enu`: sensor world coordinates in ENU `[m]`
- `R_enu_to_body`: `3 × 3` (or `(N, 3, 3)`) ENU-to-body rotation matrix
- `rng`: dedicated reproducible `np.random.Generator`

See [examples/plug_custom_sensor.py](examples/plug_custom_sensor.py) for a complete runnable reference.

---

## 8. Guide for Calibration, Compensation & Detection Teams

### Testing In-Flight Calibration (OPM calibrates Fluxgate) & Tolles-Lawson Compensation

Use `HybridSensorSuite` with a 3D maneuvering trajectory (like `generate_figure8_calibration_trajectory`) to get synchronized OPM + Fluxgate streams **plus** the exact hidden ground truth parameters to score your recovery accuracy:

```python
from src.env import (
    DroneMagneticModel,
    DroneSimulator,
    FluxgateSensor,
    HybridSensorSuite,
    MagneticEnvironment,
    OPMSensor,
    UniformEarthField,
    generate_figure8_calibration_trajectory,
)

env = MagneticEnvironment(sources=[UniformEarthField.from_preset("paris_saclay")])
traj = generate_figure8_calibration_trajectory(duration_s=20.0, sample_rate_hz=250.0)

fg_bench = FluxgateSensor.sensys_fgm3d_75()
opm_bench = OPMSensor.quspin_qtfm_gen2()
suite = HybridSensorSuite(
    drone=DroneSimulator(DroneMagneticModel.typical_uav()),
    opm=opm_bench,
    fluxgate=fg_bench,
)
flight = suite.simulate_flight(env, traj, seed=2026)

# Sensor streams for your calibration / Tolles-Lawson algorithm:
b_opm = flight.opm.b_scalar_nt       # shape (N,)
b_fg = flight.fluxgate.b_vec_nt      # shape (N, 3)
esc_i = flight.trajectory.esc_current_a

# Ground-truth parameters for scoring your algorithm:
true_A = fg_bench.calibration_matrix_A          # 3x3 affine matrix (gains + non-orthogonality)
true_b = fg_bench.bias_vec_nt                   # 3-vector zero bias [nT]
true_enu = flight.opm_platform.B_true_scalar_nt # true unperturbed ||B_ENU|| [nT]
# Individual drone interference terms are also available on flight.opm_platform:
# .B_perm_body, .B_ind_body, .B_eddy_body, .B_esc_body
```

### Scoring Mine Detectors & Building ROC Curves ($P_d$ vs. FAR)

```python
from src.data_pipeline.loader import load_catalog, load_field, load_ground_truth

field = load_field("v0")
targets = load_ground_truth("medium")   # "easy", "medium", or "hard"
catalog = load_catalog()                # dipole moment ranges & Pawnee calibration stats

# Ground-truth mine positions & moments (for scoring detections vs. false alarms):
for mine in targets.mines:
    print(mine.target_id, mine.category, mine.pos_enu, f"||m||={mine.m_mag:.4f} A*m^2")
print(f"Total clutter items: {len(targets.clutter)}")
```

You can also sweep clutter density, altitude, or target types dynamically with `generate_scenario(difficulty="hard", b0_vec=field.B0_vec, clutter_density_per_m2=0.2, seed=...)`.

---

## 9. Working With Real Datasets (Pawnee Site 2 & USGS)

### Pawnee Site 2 (Already Extracted & Ready!)
Real OSU / SPH Engineering 1 m AGL flights are already extracted in `data/processed/` and loadable in one line:
```python
from src.data_pipeline.loader import load_flight, load_catalog

opm_real = load_flight("pawnee_magnimbus_1m")  # keys: t_s, x_m, y_m, z_m, tmi_nt, tmi_anomaly_nt
fg_real = load_flight("pawnee_magdrone_1m")    # also includes b_vec_nt (N, 3)
```
To re-extract from the raw SPH CSVs:
```powershell
python Simulator/src/data_pipeline/extract_pawnee.py
```

### USGS Low-Altitude Drone Background (`field_v1_usgs.npz`)
1. Download ScienceBase item `60945ae2d34e791692e6fd69` (drone survey CSV + base station CSV) into `Simulator/data/raw/usgs/`.
2. Run the automated extractor (filters altitude within ±2 m of median, removes diurnal drift, projects to ENU, separates $\sigma = 1\text{ m}$ geological background from residual):
   ```powershell
   python Simulator/src/data_pipeline/extract_usgs.py --survey Simulator/data/raw/usgs/<survey>.csv --base Simulator/data/raw/usgs/<base>.csv
   ```
3. Once generated, switch any script or simulation from the mock background to the real USGS background simply by passing `--field v1` or `load_field("v1")`!

### Regenerating Mock Field or Ground-Truth Scenarios
```powershell
python Simulator/src/data_pipeline/extract_igrf.py        # regenerates field_v0_mock.npz
python Simulator/src/data_pipeline/generate_scenarios.py  # regenerates gt_easy/medium/hard.csv
```

---

## 10. Troubleshooting & Git Workflow Tips

- **`ModuleNotFoundError: No module named 'src'`**
  - Make sure you run commands either via `cd Simulator` + `python -m ...`, or by executing one of the scripts in `src/viz/`, `examples/`, `tests/`, or `src/data_pipeline/`. If writing your own new script outside `Simulator/src/`, either run it from `Simulator/` or add `Simulator/` to `PYTHONPATH` (`$env:PYTHONPATH = "Simulator"` in PowerShell).
- **`matplotlib is required for src/viz scripts`**
  - Run `pip install matplotlib` in your Python 3.12 environment.
- **No plot window appears when running a `viz/` script**
  - Pass `--show` to open an interactive window (without `--show`, plots save silently to a `.png` file so scripts work cleanly in automated pipelines).
- **VS Code picks the wrong Python interpreter**
  - Click the Python version in the bottom-right corner of VS Code → choose **Python 3.12**.
- **Git hygiene before opening a Pull Request**
  - Never commit files inside `Simulator/data/raw/` (already gitignored).
  - Keep `Simulator/data/processed/` lightweight (`< 5 MB` total).
  - Never import `matplotlib` inside `Simulator/src/env/` (checked automatically by `test_phase1_earth.py`).
  - Run `cd Simulator; python -m unittest discover -s tests -v` and confirm all tests pass before pushing!
