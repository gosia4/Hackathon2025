import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[1] / "models" / "rl_policy.pt"

class PolicyNet(nn.Module):
    def __init__(self,input_dim,output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim,64),
            nn.ReLU(),
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Linear(32,output_dim),
            nn.Softmax(dim=-1)
        )
    def forward(self,x):
        return self.net(x)

def load_policy(input_dim=5,output_dim=3):
    p = PolicyNet(input_dim,output_dim)
    if POLICY_PATH.exists():
        p.load_state_dict(torch.load(POLICY_PATH,map_location="cpu"))
    return p

def state_from_riskmap(risk_map):
    arr = np.array([r.get("risk",0.0) for r in risk_map])
    if arr.size==0:
        arr = np.zeros(1)
    return {
        "mean":float(arr.mean()),
        "max":float(arr.max()),
        "min":float(arr.min()),
        "std":float(arr.std()),
        "count":int(arr.size)
    }

def select_action(policy, state):
    s = np.array([state["mean"],state["max"],state["min"],state["std"],state["count"]],dtype=np.float32)
    t = torch.from_numpy(s)
    probs = policy(t)
    idx = int(torch.argmax(probs).item())
    if idx==0:
        return {"tests":1,"strategy":"low"}
    if idx==1:
        return {"tests":3,"strategy":"medium"}
    return {"tests":5,"strategy":"high"}
