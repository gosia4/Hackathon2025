import joblib
import numpy as np
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "world_model.pkl"

def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

def predict_risk_grid(map_cells, wind_speed, wind_dir):
    model = load_model()
    X = []
    for c in map_cells:
        x = [
            c.get("x",0),
            c.get("y",0),
            c.get("base_contamination",0.0),
            wind_speed,
            wind_dir_to_deg(wind_dir)
        ]
        X.append(x)
    X = np.array(X)
    if model is None:
        base = X[:,2]
        wind_factor = np.clip(X[:,3]/10.0,0,1)*0.2
        return (base + wind_factor).tolist()
    preds = model.predict(X)
    preds = np.clip(preds,0.0,1.0)
    return preds.tolist()

def wind_dir_to_deg(d):
    if isinstance(d,str):
        d = d.upper()
        if d=="N": return 0
        if d=="E": return 90
        if d=="S": return 180
        if d=="W": return 270
    try:
        return float(d)
    except:
        return 0.0
