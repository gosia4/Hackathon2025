from app.world_model import predict_risk_grid

def compute_heatmap(payload):
    map_cells = payload.get("map",[])
    wind_speed = payload.get("wind_speed",0.0)
    wind_dir = payload.get("wind_dir","N")
    risk = predict_risk_grid(map_cells, wind_speed, wind_dir)
    indexed = []
    for i,c in enumerate(map_cells):
        indexed.append({"cell_id":c.get("id",i),"x":c.get("x",0),"y":c.get("y",0),"risk":risk[i]})
    return {"heatmap":indexed}
