import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- 0. REPRODUCIBILITY ---
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

FEATURES = ['room_x', 'room_y', 'room_z', 'fire_x', 'fire_y', 'peak_hrr', 'fire_load_mj']
TARGETS = ['aset', 'rset']

# --- 1. DATA LOADING & LEAK-FREE SPLIT ---
print("Project Sentinel: Loading master_training_matrix.csv...")
df = pd.read_csv("master_training_matrix.csv")

# Cap infinite "Safe" values to max simulation time (300s)
df['aset'] = df['aset'].replace(9999.0, 300.0)
df['rset'] = df['rset'].replace(9999.0, 300.0)

X = df[FEATURES].values
y = df[TARGETS].values

# 80/20 Train/Test Split BEFORE any scaling (eliminates data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED
)
print(f"Dataset split -> Train: {len(X_train)} runs | Unseen Test: {len(X_test)} runs")

# Save training envelope bounds for Out-of-Distribution (OOD) guardrails in app.py
bounds = {
    col: {"min": float(X_train[:, i].min()), "max": float(X_train[:, i].max())}
    for i, col in enumerate(FEATURES)
}
with open("bounds.json", "w") as f:
    json.dump(bounds, f, indent=2)

# Fit scalers ONLY on training data
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

joblib.dump(scaler_X, 'scaler_X.pkl')
joblib.dump(scaler_y, 'scaler_y.pkl')


def evaluate_predictions(name, y_true, y_pred):
    """Returns MAE and RMSE in real engineering units (seconds)."""
    aset_mae = mean_absolute_error(y_true[:, 0], y_pred[:, 0])
    aset_rmse = np.sqrt(mean_squared_error(y_true[:, 0], y_pred[:, 0]))
    rset_mae = mean_absolute_error(y_true[:, 1], y_pred[:, 1])
    rset_rmse = np.sqrt(mean_squared_error(y_true[:, 1], y_pred[:, 1]))
    return {
        "Model": name,
        "ASET_MAE_s": round(float(aset_mae), 2),
        "ASET_RMSE_s": round(float(aset_rmse), 2),
        "RSET_MAE_s": round(float(rset_mae), 2),
        "RSET_RMSE_s": round(float(rset_rmse), 2),
    }


# --- 2. CLASSICAL BASELINES ---
results = []

# Baseline A: Ridge Regression (Linear)
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train_scaled)
ridge_pred = scaler_y.inverse_transform(ridge.predict(X_test_scaled))
results.append(evaluate_predictions("Ridge Regression", y_test, ridge_pred))

# Baseline B: Random Forest (Non-linear Tree Ensemble)
rf = RandomForestRegressor(n_estimators=200, random_state=SEED)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
results.append(evaluate_predictions("Random Forest", y_test, rf_pred))


# --- 3. PYTORCH SURROGATE WITH MC DROPOUT ---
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
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)

model = SurrogateEngine(dropout_rate=0.10)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)

epochs = 500
model.train()
for epoch in range(epochs):
    optimizer.zero_grad()
    preds = model(X_train_t)
    loss = criterion(preds, y_train_t)
    loss.backward()
    optimizer.step()

# Deterministic Evaluation on Unseen Test Set
model.eval()
with torch.no_grad():
    nn_pred_scaled = model(X_test_t).numpy()
nn_pred = scaler_y.inverse_transform(nn_pred_scaled)
results.append(evaluate_predictions("PyTorch MLP (Sentinel)", y_test, nn_pred))

# --- 4. SAVE ARTIFACTS & PRINT BENCHMARK TABLE ---
torch.save(model.state_dict(), 'surrogate_brain.pth')

with open("metrics.json", "w") as f:
    json.dump(results, f, indent=2)

results_df = pd.DataFrame(results)
print("\n=== UNSEEN TEST SET BENCHMARK (IN SECONDS) ===")
print(results_df.to_string(index=False))
print("\nSaved: surrogate_brain.pth, scaler_X.pkl, scaler_y.pkl, bounds.json, metrics.json")