import random

def simulate_in_lambda(payload):
    episodes = int(payload.get("episodes",5))
    results = []
    for e in range(episodes):
        r = random.random()
        cost = random.uniform(0,1)
        results.append({"episode":e,"reward":r,"cost":cost})
    return {"simulations":results}
