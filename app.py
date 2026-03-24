"""
Air Quality CO Forecasting Microservice
Exposes the TransformerForecaster model from Module 4.
Predicts the next hour's CO concentration (mg/m³) from a 24-hour window
of 13 sensor and meteorological features.
"""
import math, os, pickle
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, request, jsonify

app = Flask(__name__)

# ── Model definition (must match training) ─────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    def forward(self, x):
        return self.dropout(x + self.pe[:x.size(0)])

class TransformerForecaster(nn.Module):
    def __init__(self, n_features=13, d_model=64, nhead=4, d_hid=256, nlayers=3, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pe   = PositionalEncoding(d_model, dropout)
        el = nn.TransformerEncoderLayer(d_model, nhead, d_hid, dropout, batch_first=False)
        self.enc  = nn.TransformerEncoder(el, nlayers)
        self.head = nn.Linear(d_model, 1)
        self.d_model = d_model
    def forward(self, x):
        x = x.permute(1, 0, 2)
        x = self.proj(x) * math.sqrt(self.d_model)
        x = self.pe(x)
        x = self.enc(x)
        return self.head(x[-1]).squeeze(-1)

# ── Load model + scaler ────────────────────────────────────────────────────────
with open("air_quality_meta.pkl", "rb") as f:
    meta = pickle.load(f)

FEATURES    = meta["features"]
SEQ_LEN     = meta["seq_len"]
TARGET_MEAN = meta["target_mean"]
TARGET_STD  = meta["target_std"]
scaler      = meta["scaler"]

model = TransformerForecaster()
model.load_state_dict(torch.load("air_quality_model.pt", map_location="cpu"))
model.eval()

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "service": "Air Quality CO Forecasting API",
        "model": "TransformerForecaster (Module 4)",
        "description": "Predicts next-hour CO concentration (mg/m³) from a 24-hour sensor window",
        "version": "1.0",
        "endpoints": {
            "GET  /":        "Service info (this page)",
            "GET  /health":  "Health check",
            "GET  /features":"List of required input features",
            "POST /predict": "Predict next-hour CO concentration"
        }
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/features", methods=["GET"])
def features():
    return jsonify({
        "seq_len": SEQ_LEN,
        "features": FEATURES,
        "description": "POST /predict expects 'window': a list of 24 rows, each with these 13 features in order"
    })

@app.route("/predict", methods=["POST"])
def predict():
    """
    Input JSON:
    {
        "window": [
            [co, s1_co, nmhc, c6h6, s2_nmhc, nox, s3_nox, no2, s4_no2, s5_o3, T, RH, AH],
            ... (24 rows total, one per hour)
        ]
    }

    Output JSON:
    {
        "predicted_CO_mg_m3": float,   # next-hour CO concentration in mg/m³
        "units": "mg/m³",
        "model": "TransformerForecaster",
        "input_hours": 24
    }
    """
    data = request.get_json(force=True)

    if "window" not in data:
        return jsonify({"error": "Missing field: 'window'. Expected list of 24 rows x 13 features."}), 400

    window = data["window"]
    if len(window) != SEQ_LEN:
        return jsonify({"error": f"'window' must have exactly {SEQ_LEN} rows, got {len(window)}."}), 400
    for i, row in enumerate(window):
        if len(row) != len(FEATURES):
            return jsonify({"error": f"Row {i} has {len(row)} values; expected {len(FEATURES)}."}), 400

    try:
        arr = np.array(window, dtype=np.float32)           # (24, 13)
        arr_scaled = scaler.transform(arr)                 # normalise
        x = torch.tensor(arr_scaled, dtype=torch.float32).unsqueeze(0)  # (1, 24, 13)

        with torch.no_grad():
            pred_scaled = model(x).item()

        # Inverse-transform only the CO column
        pred_co = pred_scaled * TARGET_STD + TARGET_MEAN

        return jsonify({
            "predicted_CO_mg_m3": round(float(pred_co), 4),
            "units": "mg/m\u00b3",
            "model": "TransformerForecaster",
            "input_hours": SEQ_LEN
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
