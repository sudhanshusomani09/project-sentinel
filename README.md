# Project Sentinel: Real-Time Fire Physics Surrogate

A PyTorch physics surrogate trained on **NIST Fire Dynamics Simulator (FDS)** Large Eddy Simulation (LES) runs to predict life-safety egress metrics (**ASET** and **RSET**) in **~25–50 ms** instead of minutes/hours—complete with **Monte Carlo Dropout uncertainty quantification** and **Out-of-Distribution (OOD) guardrails**.

🔗 **Live Demo:** `https://project-sentinel-mgxiymorjpkyjut4gbhnot.streamlit.app/`

![Project Sentinel Demo](assets/demo_in_dist.png) 
![OOD Guardrail Warning](assets/demo_ood_guardrail.png)
![Dual-Engine FDS Validation](assets/demo_ood_guardrail_1.png)

---

## System Architecture
```text
Parametric FDS DOE (115 LES Runs)
        │  (Ephemeral Data Factory: auto-deletes heavy 3D meshes post-extraction)
        ▼
Leak-Free Preprocessing (80/20 Split → StandardScaler fit on Train only)
        │
        ▼
PyTorch MLP Surrogate (7 → 64 → 64 → 32 → 2, Dropout p=0.10)
        │
        ▼
Streamlit 3D Digital Twin (50x MC Dropout Passes → Mean ± 95% CI + OOD Guardrails)