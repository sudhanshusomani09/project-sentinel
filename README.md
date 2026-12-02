<div align="center">

# 🔥 Project Sentinel
### Real-Time Fire Physics Surrogate & Uncertainty-Aware 3D Digital Twin

**Replacing minutes-to-hours of Computational Fluid Dynamics (CFD) with ~25–50 ms physics-grounded inference, calibrated Monte Carlo Dropout uncertainty intervals, and automated Out-of-Distribution (OOD) guardrails.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://share.streamlit.io)
[![Physics](https://img.shields.io/badge/Solver-NIST_FDS_(LES)-00599C?style=for-the-badge)](https://pages.nist.gov/fds-smv/)

[**🚀 Live Interactive Demo**](https://project-sentinel-mgxiymorjpkyjut4gbhnot.streamlit.app/) · [**📊 Benchmarks**](#benchmarks) · [**🧪 Engineering Mistakes & Fixes**](#mistakes) · [**🗺️ Roadmap**](#roadmap)

</div>

---

![Project Sentinel In-Distribution Inference](assets/demo_in_dist.png)

---

## 📌 Table of Contents
1. [The Problem: "Safety Latency" in Fire Engineering](#-1-the-problem-safety-latency-in-fire-engineering)
2. [Why NIST FDS (LES) Over RANS & General CFD](#-2-why-nist-fds-les-over-rans--general-cfd)
3. [Initial Vision vs. Engineering Execution](#-3-initial-vision-vs-engineering-execution)
4. [System Architecture](#-4-system-architecture)
5. [Engineering Mistakes, Bottlenecks & Fixes](#-5-engineering-mistakes-bottlenecks--fixes)
6. [Current Scenario & Held-Out Benchmarks](#-6-current-scenario--held-out-benchmarks)
7. [Live Out-of-Distribution (OOD) Guardrail Verification](#-7-live-out-of-distribution-ood-guardrail-verification)
8. [Verification, Validation (V&V) & Trust Framework](#-8-verification-validation-vv--trust-framework)
9. [Future Scope & Roadmap](#-9-future-scope--roadmap)
10. [Local Setup & Reproducibility](#-10-local-setup--reproducibility)

---

## 🎯 1. The Problem: "Safety Latency" in Fire Engineering

Industrial fire safety is shifting globally from prescriptive checklists toward **Performance-Based Design (PBD)**—proving quantitatively that occupants can evacuate safely before tenability limits fail ($\text{ASET} > \text{RSET}$). Yet day-to-day fire auditing remains trapped in a **Safety Latency** gap:

* **Static Checklists Ignore Dynamic Physics:** Traditional audits capture a manual snapshot in time. They cannot reveal invisible, non-linear hazards like buoyancy-driven smoke logging, ceiling-jet heat accumulation, or rare **"Black Swan" failure cascades** triggered when a facility layout or fuel load changes.
* **High-Fidelity CFD Is Too Slow for Real-Time Iteration:** Gold-standard fire solvers like **NIST Fire Dynamics Simulator (FDS)** require specialized expertise and take minutes to hours per scenario. Engineers cannot run hundreds of "what-if" layout stress tests interactively during design reviews.
* **Black-Box AI Is Dangerous in Life Safety:** Standard machine learning surrogates output confident numbers even when queried far outside their training data. In life-safety engineering, **silent extrapolation is unacceptable**—a trustworthy surrogate must quantify its own uncertainty and explicitly refuse blind extrapolation.

> **Core Objective:** Compress high-fidelity FDS fire simulations into a millisecond-scale PyTorch surrogate inside an interactive 3D Digital Twin—complete with **calibrated 95% confidence intervals** and **automated OOD guardrails** backed by side-by-side C++ FDS verification.

---

## 🔬 2. Why NIST FDS (LES) Over RANS & General CFD

A foundational engineering decision was selecting the ground-truth physics solver used to generate training data:

| Criterion | NIST FDS (Selected) | General-Purpose CFD (ANSYS / RANS) | OpenFOAM / FireFOAM |
| :--- | :--- | :--- | :--- |
| **Turbulence Model** | **Large Eddy Simulation (LES)** natively captures violent, transient fire plumes and eddies. | Defaults to **RANS**, which time-averages turbulence and risks smoothing out lethal temperature/smoke spikes. | Supports LES, but requires heavier unstructured-grid compute overhead. |
| **Life-Safety Telemetry** | Native fire chemistry, soot yield, smoke obscuration (`%/m`), visibility, and ceiling-jet heat transfer. | Requires custom UDFs/programming for fire-specific tenability and FED toxicity outputs. | Steep C++ coupling overhead for structural/audit workflows. |
| **Regulatory Acceptance** | Globally recognized standard continuously validated under **ASTM E1355** & NIST V&V volumes. | Strong aerospace/industrial trust, but requires extra justification for fire AHJs. | Primarily academic/research acceptance. |
| **AI Data Economics** | **Open-source & headless**—enables automated generation of hundreds/thousands of runs at zero license cost. | Commercial HPC licensing makes 1,000+ automated ML runs economically prohibitive. | Open-source, but slower per run due to unstructured meshes. |

---

## 🧭 3. Initial Vision vs. Engineering Execution

### The Initial Vision ("Generative Fire Intelligence")
Project Sentinel began as an ambitious 4-stage concept to turn static 2D factory floor plans into living, predictive safety twins:
1. **Ingestion:** 2D floor plan (JPG/PDF) → Computer Vision segmentation + `IfcOpenShell` 3D extrusion.
2. **The Forge:** Automated cloud-parallel multiphysics scenario generation (100–3,000+ `.fds` runs).
3. **The Brain:** Physics-Informed Neural Network (PINN) surrogate compressing gigabytes of CFD tensors into megabytes of weights.
4. **The Edge:** Real-time 3D interactive "what-if" dashboard + **NSGA-II** multi-objective optimization for sprinkler/sensor placement + automated compliance reporting.

### Pragmatic Scoping & Business/Engineering Reality
Evaluating real hardware constraints (**8 GB RAM, 4 GB RTX 3050 VRAM, zero paid cloud APIs**) and life-safety liability led to a critical architectural pivot:
* **Build & Validate the Core Physics Engine First:** Instead of building fragile UI/vision wrappers around an unproven model, development focused strictly on proving the **automated FDS data factory → surrogate brain → dual-engine validation loop**.
* **Global Surrogate vs. On-Demand SaaS:** Shipping an "empty" SaaS that triggers live 100-run FDS training batches per user creates a compute-cost trap and severe legal liability if non-engineers input invalid fire physics. Pre-training a rigorously bounded surrogate with explicit OOD warnings and local FDS verification provides both fast unit economics and engineering defensibility.

---

## 🏗️ 4. System Architecture

```mermaid
flowchart TD
    A[Parametric FDS DOE<br/>115 Randomized LES Runs] -->|Ephemeral Data Factory| B[Extract ASET / RSET CSV<br/>& Auto-Purge 3D Binaries]
    B --> C[Leak-Free Preprocessing<br/>80/20 Split: 92 Train / 23 Test]
    C --> D[Train-Only StandardScaler<br/>& bounds.json Envelope]
    D --> E[PyTorch MLP Surrogate<br/>7 → 64 → 64 → 32 → 2<br/>Dropout p=0.10]
    D --> F[Classical Baselines<br/>Ridge & Random Forest]
    E --> G[Streamlit 3D Digital Twin<br/>50x MC Dropout Passes]
    D --> H[Automated OOD Guardrail<br/>Flags Out-of-Envelope Inputs]
    H --> G
    G --> I[Live Verdict: ASET ± 95% CI<br/>vs. RSET ± 95% CI]
    G -.->|Local Mode Only| J[Dual-Engine QA Validator<br/>Side-by-Side 300s C++ FDS]
```

### Core Technical Components
1. **Ephemeral Data Factory (`data_factory.py` & `fds_compiler`):** FDS generates gigabytes of `.s3d` and volumetric mesh binaries per simulation. To prevent local storage exhaustion, an automated Python factory generates randomized `.fds` input scripts, executes the solver, extracts life-safety telemetry (**ASET** at `60°C` ceiling temperature; **RSET** at `3.28 %/m` smoke obscuration + `35 s` pre-movement/evacuation buffer), logs them to `master_training_matrix.csv`, and immediately deletes the heavy volumetric files.
2. **Uncertainty-Aware PyTorch Brain (`train_ai.py`):** A 4-layer MLP (`7 → 64 → 64 → 32 → 2`) regularized with `nn.Dropout(0.10)` and L2 weight decay (`1e-4`). Keeping dropout active across **50 stochastic forward passes** at inference time yields calibrated epistemic uncertainty (`Mean ± 95% CI`) in **~23–48 ms** on CPU.
3. **Interactive 3D Digital Twin & QA Validator (`app.py`):** Renders an interactive 3D Plotly compartment, checks every slider input against `bounds.json`, runs instant MC Dropout inference, and—when run locally with NIST FDS installed—triggers a live **Dual-Engine Validation** comparing AI predictions directly against a fresh 300-second FDS simulation.

---

<a name="mistakes"></a>
## 🛠️ 5. Engineering Mistakes, Bottlenecks & Fixes

Every major architectural choice in `v1.0` was forged by diagnosing real mathematical, physical, and ML failures during development:

| Phase / Experiment | What Went Wrong | Root-Cause Diagnosis | Engineering Fix |
| :--- | :--- | :--- | :--- |
| **Sprint 01: DeepXDE PINN (Unscaled Data)** | Neural training stalled with a massive data loss (`8,310`), off by hundreds of degrees Celsius. | Raw temperatures (`20°C–500°C`) caused exploding gradients against small initial weights. | Applied strict min-max / `StandardScaler` normalization, dropping training loss to `8.92e-03`. |
| **Sprint 01–02.5: Pure Heat-Diffusion PINN** | Without wall BCs, the PINN hallucinated a **"Ghost Fire"** ramp in the room corner. Adding cold Dirichlet walls ($T_{\text{wall}}=20^\circ\text{C}$) looked plausible only because walls acted as an infinite heat sink. Switching to adiabatic Neumann walls ($\frac{\partial T}{\partial n}=0$) caused the optimizer to collapse into an unphysical loophole (hot ambient ~`280°C`, cool sensor). | The pure diffusion PDE ($\frac{\partial T}{\partial t} - \alpha \nabla^2 T = 0$) had **no volumetric heat source term ($+\dot{Q}$)** and no buoyancy-driven turbulent convection. | Pivoted from incomplete PDE-only PINNs to a **data-driven LES surrogate** trained directly on full Navier-Stokes + combustion FDS telemetry. |
| **Local Storage & Compute Ceiling** | 3D FDS output files rapidly threatened hard-drive capacity and capped local generation at 115 runs (using 20 cm coarse meshes). | High I/O and CPU cost of transient 3D LES on an 8 GB RAM / 4 GB VRAM workstation. | Engineered the **Ephemeral Data Factory** to harvest CSV telemetry and auto-purge 3D binaries after every run. |
| **Draft PoC Overfitting & Data Leakage** | Initial PoC (`train_ai.py`) trained on 100% of all 115 runs for 1,000 epochs with scalers fit on the entire dataset—masking true generalization error (**43.52% ASET error** on a 300s test case vs. 6.35% RSET error). | Zero held-out test split, scaler leakage across train/test boundaries, no regularization, and uncalibrated `9999.0` survival sentinels. | Rebuilt `train_ai.py` with a leak-free **80/20 split (`92 Train / 23 Unseen Test`)**, train-only scalers, survival capping at `300.0 s`, `Dropout(0.10)` + weight decay, and classical baselines. |
| **Silent Extrapolation Risk** | Querying room dimensions (`14 m`) or fire intensities (`4000 kW`) beyond the dataset produced confident-looking numbers despite diverging from physical reality. | MLPs cannot extrapolate safely outside their training convex hull. | Automated `bounds.json` extraction during training and wired hard **Out-of-Distribution (OOD) UI warnings** + MC Dropout uncertainty bands. |

---

<a name="benchmarks"></a>
## 📊 6. Current Scenario & Held-Out Benchmarks

`Project Sentinel v1.0` is trained on **92 FDS runs** and evaluated on **23 completely unseen FDS simulations** (`seed = 42`), measured strictly in real engineering units (**seconds**) rather than abstract scaled loss:

| Model | ASET MAE (s) | ASET RMSE (s) | RSET MAE (s) | RSET RMSE (s) | Inference Speed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** *(Linear Baseline)* | 14.39 | 19.04 | 2.58 | 3.38 | < 1 ms |
| **Random Forest** *(200 Trees)* | 9.84 | **13.86** | **1.33** | **1.73** | ~15 ms |
| **PyTorch MLP (Sentinel)** | **9.19** | 14.98 | 1.64 | 2.30 | **~23–48 ms** *(50 MC passes)* |

### Engineering Analysis of the Results
* **36.1% Improvement Over Linear Physics:** On non-linear thermal tenability (**ASET**), the PyTorch surrogate achieves **9.19 s MAE**—cutting error by **36.1%** over Ridge Regression (`14.39 s`) and outperforming Random Forest (`9.84 s`).
* **High-Precision Smoke Detection (RSET):** Because smoke layer descent scales smoothly with compartment volume and HRR, RSET is predicted within **1.64 s MAE** (~3–4% relative error).
* **Honest Small-Data Trade-Off:** At $N=92$ training cases, Random Forest remains highly competitive—edging out PyTorch on RSET MAE by `0.31 s` and ASET RMSE by `1.12 s` (indicating 1–2 high-variance thermal outliers pull the MLP's squared error up). PyTorch is retained as the primary engine because it wins on ASET MAE, natively enables **Monte Carlo Dropout uncertainty quantification**, and remains differentiable for future gradient-based inverse design.

<details>
<summary><strong>📐 Click to expand exact 7-input training envelope & target ranges (115 FDS runs)</strong></summary>

| Variable | Type | Trained Min | Trained Max | Unit |
| :--- | :---: | :---: | :---: | :---: |
| `room_x` | Input | 3.2 | 9.9 | m |
| `room_y` | Input | 3.1 | 9.9 | m |
| `room_z` | Input | 3.0 | 5.0 | m |
| `fire_x` | Input | 0.5 | 9.0 | m |
| `fire_y` | Input | 0.5 | 8.1 | m |
| `peak_hrr` | Input | 119.8 | 2987.0 | kW |
| `fire_load_mj` | Input | 63.5 | 1999.1 | MJ |
| `aset` | Target | 6.02 | 158.04 *(cap: 300.0)* | s |
| `rset` | Target | 39.01 | 59.03 *(cap: 300.0)* | s |

</details>

---

## 🚨 7. Live Out-of-Distribution (OOD) Guardrail Verification

To stress-test failure handling, Sentinel was queried with an out-of-envelope warehouse scenario (**14.0 m × 6.0 m × 4.0 m** room, **4,000 kW** peak HRR—exceeding the training limits of `9.9 m` and `2,987 kW`):

1. **Pre-Inference Guardrail Triggered:** Before the user even clicked predict, Sentinel flagged both `room_x` and `peak_hrr` violations and instructed full FDS verification.
2. **Side-by-Side Ground-Truth Proof:** Running the local Dual-Engine 300s FDS solver confirmed a **27.7 s ASET divergence** (`5.1 s` FDS vs. `32.4 s ± 6.4 s` AI) and **4.4 s RSET error** (`40.1 s` FDS vs. `44.5 s ± 1.3 s` AI).

This live stress test proves why automated convex-hull/bounds checking is mandatory for safety-critical scientific ML tools.

![OOD Guardrail Warning](assets/demo_ood_guardrail.png)
![Dual-Engine Local FDS Validation](assets/demo_ood_guardrail_1.png)

---

## 🛡️ 8. Verification, Validation (V&V) & Trust Framework

Regulators do not blindly certify simulation software—they certify **methodology, validation evidence, and quantified uncertainty**. Project Sentinel's V&V roadmap is structured around established fire and CFD engineering standards:

* **ASTM E1355 & ISO 16730-1:** Formal predictive capability assessment and uncertainty quantification for deterministic fire models.
* **ASME V&V 20 & Grid Sensitivity:** Transitioning training data from coarse `20 cm` PoC meshes to grid-independent meshes verified across `20 cm → 10 cm → 5 cm` convergence studies.
* **Risk-Proportional Validation ($\text{Risk} = \text{Model Influence} \times \text{Decision Consequence}$):** Positioning the neural surrogate explicitly as a **fast conceptual pre-screener**—with mandatory full FDS verification whenever safety margins are tight or OOD flags trigger.

---

<a name="roadmap"></a>
## 🗺️ 9. Future Scope & Roadmap

- [ ] **Phase 1 — Scale Synthetic DOE (115 → 3,000+ Cases):** Orchestrate cloud-parallel FDS sweeps (e.g., `Inductiva.ai` / AWS Batch) using Latin Hypercube Sampling across wider room aspect ratios, ventilation openings (doors/windows), and finer grid resolutions.
- [ ] **Phase 2 — Multi-Hazard & Arbitrary 3D Geometry:** Upgrade from a fixed 7-feature MLP to a **Graph Neural Network (GNN) / Fourier Neural Operator (FNO)** ingesting arbitrary 3D CAD/BIM layouts (via `BlenderFDS` / `IfcOpenShell`) and multiple simultaneous fire hazards.
- [ ] **Phase 3 — Spatio-Temporal 3D Fields & Structural Coupling:** Expand outputs beyond scalar ASET/RSET to predict full 3D temperature/visibility fields $T(x,y,z,t)$ and incident wall heat flux for coupled thermal-structural FEA.
- [ ] **Phase 4 — Generative Design Optimization (`NSGA-II`):** Wrap the millisecond surrogate inside a `pymoo` **NSGA-II** evolutionary optimizer to compute Pareto-optimal sprinkler and smoke-detector placements that maximize evacuation margin while minimizing hardware CAPEX.

---

## 💻 10. Local Setup & Reproducibility

### Quickstart
```bash
# 1. Clone the repository
git clone [https://github.com/sudhanshusomani09/project-sentinel.git](https://github.com/sudhanshusomani09/project-sentinel.git)
cd project-sentinel

# 2. Install dependencies
pip install -r requirements.txt

# 3. Reproduce the leak-free 80/20 split, scalers, bounds, and benchmark table
python train_ai.py

# 4. Launch the interactive 3D Digital Twin & Surrogate UI
streamlit run app.py
```

> **Note on Cloud vs. Local Mode:** On Streamlit Community Cloud (or machines without NIST FDS installed), `app.py` runs seamlessly in **Cloud Demo Mode** with live 3D visualization, MC Dropout inference, and OOD guardrails. Installing NIST FDS locally unlocks the **Dual-Engine Side-by-Side FDS Validator**.

### Repository Structure
```text
project-sentinel/
├── app.py                      # Cloud-safe Streamlit 3D UI, MC Dropout UQ & OOD guardrails
├── train_ai.py                 # Leak-free 80/20 split, Ridge/RF baselines & PyTorch training
├── master_training_matrix.csv  # 115 parametric NIST FDS LES simulation runs
├── surrogate_brain.pth         # Trained PyTorch MLP weights (Dropout p=0.10)
├── scaler_X.pkl / scaler_y.pkl # Train-only StandardScalers
├── bounds.json                 # Training parameter envelope for OOD detection
├── metrics.json                # Held-out test set benchmark metrics
├── requirements.txt            # Minimal cloud deployment dependencies
└── assets/                     # In-distribution & OOD validation screenshots
```

---

<div align="center">
Built by <strong>Sudhanshu Somani</strong> · Computational Mechanical Engineering & Scientific ML
</div>