from app.risk_map import compute_heatmap
from app.rl_agent import load_policy, state_from_riskmap, select_action
from app.safety_layer import enforce_safety
from app.lambda_service import simulate_in_lambda

def predict_risk(payload):
    return compute_heatmap(payload)

def recommend_plan(payload):
    heat = compute_heatmap(payload)
    risk_map = heat["heatmap"]
    policy = load_policy()
    state = state_from_riskmap(risk_map)
    raw_action = select_action(policy,state)
    safe_action = enforce_safety(raw_action, budget=payload.get("budget",10))
    return {"heatmap":risk_map,"action_raw":raw_action,"action_validated":safe_action}

def simulate_episode(payload):
    return simulate_in_lambda(payload)
