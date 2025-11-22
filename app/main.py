from fastapi import FastAPI
from app.orchestrator import predict_risk, recommend_plan, simulate_episode

app = FastAPI(title="BioSecure AI Orchestrator")

@app.post("/predict-risk")
def api_predict_risk(payload: dict):
    return predict_risk(payload)

@app.post("/recommended-plan")
def api_recommend_plan(payload: dict):
    return recommend_plan(payload)

@app.post("/simulate")
def api_simulate(payload: dict):
    return simulate_episode(payload)
