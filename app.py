import json
import time
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn

# Cloud-safe import: FDS solver only runs locally where FDS is installed
try:
    from fds_compiler_trial3 import (
        generate_fds_script,
        execute_fds,
        parse_results,
        generate_audit_report,
    )
    LOCAL_FDS_AVAILABLE = True
except ImportError:
    LOCAL_FDS_AVAILABLE = False

FEATURES = ['room_x', 'room_y', 'room_z', 'fire_x', 'fire_y', 'peak_hrr', 'fire_load_mj']


# --- 1. SURROGATE ARCHITECTURE (MUST MATCH train_ai1.py) ---
class SurrogateEngine(nn.Module):
    def __init__(self, dropout_rate=0.10):
        super(SurrogateEngine, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(7, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def load_artifacts():
    scaler_X = joblib.load("scaler_X.pkl")
    scaler_y = joblib.load("scaler_y.pkl")
    model = SurrogateEngine(dropout_rate=0.10)
    model.load_state_dict(torch.load("surrogate_brain.pth", map_location="cpu", weights_only=True))
    with open("bounds.json", "r") as f:
        bounds = json.load(f)
    with open("metrics.json", "r") as f:
        metrics = json.load(f)
    return model, scaler_X, scaler_y, bounds, metrics


def predict_with_uncertainty(model, scaler_X, scaler_y, input_array, n_samples=50):
    """Runs Monte Carlo Dropout (N stochastic passes) for 95% confidence intervals."""
    input_scaled = scaler_X.transform(input_array)
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    # Keep dropout active during inference for epistemic uncertainty
    model.train()
    preds_list = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_samples):
            out_scaled = model(input_tensor).numpy()
            out_real = scaler_y.inverse_transform(out_scaled)[0]
            preds_list.append(out_real)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    model.eval()

    preds = np.array(preds_list)
    mean = preds.mean(axis=0)
    ci_95 = 1.96 * preds.std(axis=0)
    return mean, ci_95, latency_ms


def check_ood(input_dict, bounds):
    """Flags any parameter outside the FDS training envelope."""
    warnings = []
    for key, val in input_dict.items():
        b_min, b_max = bounds[key]["min"], bounds[key]["max"]
        if val < b_min or val > b_max:
            warnings.append(f"`{key}` = {val} (trained range: {b_min:.1f} – {b_max:.1f})")
    return warnings


# --- 2. PAGE CONFIG & HEADER ---
st.set_page_config(page_title="Project Sentinel — Fire Physics Surrogate", layout="wide")
st.title("Project Sentinel: Real-Time Fire Physics Surrogate")
st.markdown(
    "PyTorch surrogate trained on NIST Fire Dynamics Simulator (FDS) LES runs to predict "
    "**ASET** and **RSET** with Monte Carlo Dropout uncertainty quantification."
)
st.markdown("---")

try:
    model, scaler_X, scaler_y, bounds, metrics = load_artifacts()
except Exception as e:
    st.error(f"Failed to load model artifacts. Run `train_ai1.py` first. Error: {e}")
    st.stop()

# --- 3. SIDEBAR: FACILITY & HAZARD INPUTS ---
st.sidebar.header("Facility Geometry")
room_x = st.sidebar.slider("Length X [m]", 3.0, 15.0, 6.0, 0.5)
room_y = st.sidebar.slider("Width Y [m]", 3.0, 15.0, 6.0, 0.5)
room_z = st.sidebar.slider("Height Z [m]", 3.0, 8.0, 4.0, 0.5)

st.sidebar.header("Fire Hazard (Source 1)")
fire_x = st.sidebar.slider("Fire X [m]", 0.5, room_x - 0.5, min(3.0, room_x - 0.5), 0.5)
fire_y = st.sidebar.slider("Fire Y [m]", 0.5, room_y - 0.5, min(3.0, room_y - 0.5), 0.5)
peak_hrr = st.sidebar.number_input("Peak HRR [kW]", 100.0, 5000.0, 1000.0, 100.0)
fire_load_mj = st.sidebar.number_input("Total Fire Load [MJ]", 50.0, 5000.0, 800.0, 50.0)

input_dict = {
    "room_x": room_x,
    "room_y": room_y,
    "room_z": room_z,
    "fire_x": fire_x,
    "fire_y": fire_y,
    "peak_hrr": peak_hrr,
    "fire_load_mj": fire_load_mj,
}
input_array = np.array([[input_dict[k] for k in FEATURES]])

# --- 4. MAIN LAYOUT: 3D DIGITAL TWIN + LIVE INFERENCE ---
col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("3D Compartment Digital Twin")
    fig = go.Figure()
    fig.add_trace(
        go.Mesh3d(
            x=[0, room_x, room_x, 0],
            y=[0, 0, room_y, room_y],
            z=[0, 0, 0, 0],
            color="lightgray",
            opacity=0.5,
            name="Floor",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[fire_x],
            y=[fire_y],
            z=[0.2],
            mode="markers+text",
            marker=dict(size=12, color="red", symbol="square"),
            name="Fire Source",
            text=[f"{peak_hrr:.0f} kW"],
            textposition="top center",
        )
    )
    fig.update_layout(
        scene=dict(
            xaxis=dict(title="X [m]", range=[0, room_x]),
            yaxis=dict(title="Y [m]", range=[0, room_y]),
            zaxis=dict(title="Z [m]", range=[0, room_z]),
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("Instant Surrogate Inference (MC Dropout)")

    ood_warnings = check_ood(input_dict, bounds)
    if ood_warnings:
        st.warning(
            "**Out-of-Distribution (OOD) Warning:** Inputs exceed the FDS training envelope. "
            "Run full FDS validation before trusting this prediction:\n- "
            + "\n- ".join(ood_warnings)
        )

    if st.button("Predict ASET / RSET", type="primary", use_container_width=True):
        mean, ci_95, latency_ms = predict_with_uncertainty(
            model, scaler_X, scaler_y, input_array, n_samples=50
        )
        aset_mean, rset_mean = mean[0], mean[1]
        aset_ci, rset_ci = ci_95[0], ci_95[1]

        st.success(f"50 MC Dropout passes completed in **{latency_ms:.1f} ms**")

        m1, m2 = st.columns(2)
        m1.metric("Predicted ASET", f"{aset_mean:.1f} s", f"± {aset_ci:.1f} s (95% CI)", delta_color="off")
        m2.metric("Predicted RSET", f"{rset_mean:.1f} s", f"± {rset_ci:.1f} s (95% CI)", delta_color="off")

        margin = aset_mean - rset_mean
        if margin > 0:
            st.info(f"**Life Safety Verdict: PASS** (Safety Margin: +{margin:.1f} s)")
        else:
            st.error(f"**Life Safety Verdict: FAIL** (Deficit: {margin:.1f} s)")

# --- 5. MODEL BENCHMARKS ---
st.markdown("---")
st.subheader("Unseen Test Set Benchmarks (23 Held-Out FDS Runs)")
st.dataframe(pd.DataFrame(metrics), use_container_width=True, hide_index=True)

# --- 6. OPTIONAL LOCAL FDS VALIDATION ---
st.markdown("---")
st.subheader("Dual-Engine Validation (Local FDS Solver)")
if not LOCAL_FDS_AVAILABLE:
    st.info(
        "Running in **Cloud Demo Mode**. Live C++ FDS solver execution is disabled in cloud "
        "environments; run locally with NIST FDS installed to trigger side-by-side validation."
    )
else:
    if st.button("Run Side-by-Side 300s FDS Validation", use_container_width=True):
        room_dim = {"x": room_x, "y": room_y, "z": room_z}
        fire_list = [{"x": fire_x, "y": fire_y, "peak_hrr": peak_hrr, "fire_load_mj": fire_load_mj}]
        mean, _, _ = predict_with_uncertainty(model, scaler_X, scaler_y, input_array, n_samples=50)

        with st.spinner("Executing 300s FDS simulation (~2–3 min)..."):
            generate_fds_script("validation_run", room_dim, fire_list, t_end=300.0)
            execute_fds("validation_run")
            data = parse_results("validation_run")

        if data is not None:
            time_col = data.columns[0]
            fds_aset, fds_rset = 300.0, 300.0
            haz_temp = data[data["T_Ceiling"] >= 60.0]
            if not haz_temp.empty:
                fds_aset = float(haz_temp[time_col].iloc[0])
            haz_smoke = data[data["Smoke_Det"] >= 3.28]
            if not haz_smoke.empty:
                fds_rset = float(haz_smoke[time_col].iloc[0]) + 35.0

            c1, c2 = st.columns(2)
            c1.metric("ASET (FDS vs AI)", f"{fds_aset:.1f} s", f"AI Error: {abs(mean[0]-fds_aset):.1f} s")
            c2.metric("RSET (FDS vs AI)", f"{fds_rset:.1f} s", f"AI Error: {abs(mean[1]-fds_rset):.1f} s")
        else:
            st.error("FDS execution failed.")