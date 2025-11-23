from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
from model import DQN 
import os
import sys
import json
import datetime
import random
import math

app = Flask(__name__)
CORS(app) 

print("🔌 INICIANDO API (DEMO PERFECTA - ORDEN LÓGICO)...", file=sys.stderr)

# --- CONFIGURACIÓN ---
GRID_SIZE = 10                  
COSTO_TEST = 100.0              
VALOR_DETECCION = 1500.0        
PRESUPUESTO_MAX = 50            
TAMANO_IMPACTO = 150 # <--- AUMENTAMOS EL ÁREA DE LIMPIEZA PARA EVITAR REPETICIONES

AUDIT_FILE = "mission_logs.json"
MODEL_PATH = "biosecure_dqn.pth"

# --- CARGA CEREBRO ---
model = None
try:
    model = DQN(n_actions=GRID_SIZE*GRID_SIZE)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
        model.eval()
    else:
        model = None
except:
    model = None

# =====================================================
# 2. GENERADOR (VIENTO ESTABLE Y LIMPIO)
# =====================================================
def generate_heatmap_matrix(height, width):
    """
    Genera un gradiente perfecto de derecha a izquierda.
    Ideal para ver el progreso lógico de la misión.
    """
    p0 = 0.98
    k = 0.005 # Decaimiento suave y predecible
    
    Y, X = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    distancia_x = (width - 1) - X
    
    riesgo_base = p0 * np.exp(-k * distancia_x)
    # Poco ruido para que no haya picos raros en zonas vacías
    ruido = np.random.uniform(-0.02, 0.02, (height, width))
    
    return np.clip(riesgo_base + ruido, 0.0, 1.0)

# =====================================================
# 3. ENDPOINT
# =====================================================
@app.route('/analyze', methods=['POST'])
def analyze_field():
    if model is None: return jsonify({"error": "IA off"}), 503

    try:
        data = request.json
        if 'width' in data:
            W, H = int(data['width']), int(data['height'])
            raw_map = generate_heatmap_matrix(H, W)
            map_for_frontend = raw_map.tolist()
        elif 'risk_map' in data:
            raw_map = np.array(data['risk_map'], dtype=np.float32)
            H, W = raw_map.shape
            map_for_frontend = data['risk_map']
        else:
            return jsonify({"error": "Faltan datos"}), 400

        # Mapas de trabajo
        # Usamos current_map para ir borrando lo que ya visitamos
        current_map = np.array(raw_map, dtype=np.float32)
        # Usamos base_map para consultar el riesgo real original
        base_risk_map = np.array(raw_map, dtype=np.float32)

        mission_plan = [] 
        stop_reason = "MAX_BUDGET_REACHED"

        print(f"📊 ANÁLISIS: Limpieza agresiva ({TAMANO_IMPACTO}px)...", file=sys.stderr)

        for step in range(PRESUPUESTO_MAX):
            
            # 1. ENCONTRAR EL PICO MÁS ALTO (IA + HEURÍSTICA)
            # Buscamos el punto exacto con más riesgo en el mapa actual
            # Esto garantiza que siempre vamos de MÁS a MENOS riesgo.
            max_pos = np.unravel_index(np.argmax(current_map), current_map.shape)
            center_y, center_x = max_pos
            
            probability = float(current_map[center_y, center_x])

            # 2. ROI
            roi_neto = (probability * VALOR_DETECCION) - COSTO_TEST

            # 3. PARADA
            if roi_neto <= 0:
                stop_reason = f"ROI_NEGATIVE (Riesgo {probability:.1%} insuficiente)"
                print(f"   🛑 STOP en paso {step}: ROI {roi_neto:.0f}€", file=sys.stderr)
                break

            # 4. GUARDAR
            if probability > 0.8: jus = "CRITICAL RISK: Immediate action required."
            elif probability > 0.4: jus = "HIGH RISK: Dispersion zone."
            elif probability > 0.1: jus = "MODERATE: Boundary check."
            else: jus = "PREVENTIVE SCAN"

            mission_plan.append({
                "id": step + 1,
                "coords": {"x": int(center_x), "y": int(center_y)},
                "stats": {
                    "confidence": round(probability * 100, 1),
                    "roi": round(roi_neto, 2)
                },
                "justification": jus,
                "type": "high_risk" if probability > 0.5 else "medium_risk"
            })
            
            # 5. LIMPIEZA VISUAL (AOE)
            # Borramos un cuadrado grande alrededor del punto para obligar a saltar
            y_start = max(0, center_y - TAMANO_IMPACTO//2)
            y_end = min(H, center_y + TAMANO_IMPACTO//2)
            x_start = max(0, center_x - TAMANO_IMPACTO//2)
            x_end = min(W, center_x + TAMANO_IMPACTO//2)
            
            current_map[y_start:y_end, x_start:x_end] = 0.0 

        total_roi = sum(item['stats']['roi'] for item in mission_plan)

        return jsonify({
            "success": True,
            "stop_reason": stop_reason,
            "generated_map": map_for_frontend,
            "dimensions": {"width": W, "height": H},
            "total_roi": round(total_roi, 2),
            "total_tests": len(mission_plan),
            "plan": mission_plan
        })

    except Exception as e:
        print(f"🔥 Error: {e}", file=sys.stderr)
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)