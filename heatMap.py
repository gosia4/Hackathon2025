import numpy as np
import math

def generate_heatmap_matrix(width, height):
    """
    Genera un mapa de dispersión donde la fuente es EXTERNA.
    NO HAY columna sólida al final.
    El borde derecho es simplemente la zona con más probabilidad, 
    pero está totalmente roto por el ruido (textura).
    """
    # p0 = 0.96 (Máximo teórico en el borde, pero el ruido lo bajará/subirá)
    # k = 0.004 (Decaimiento suave hacia la izquierda)
    p0, k = 0.96, 0.004
    
    # 1. Coordenadas
    Y, X = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    
    # 2. Distancia
    distancia_x = (width - 1) - X
    
    # 3. Gradiente Base (Física)
    riesgo_base = p0 * np.exp(-k * distancia_x)
    
    # 4. --- RUIDO ESTRUCTURAL (TEXTURE) ---
    # Generamos una textura de ruido fuerte (Perlin noise simulado)
    # Esto es lo que "borra" la columna perfecta.
    # Variamos entre -0.05 y +0.05
    ruido = np.random.uniform(-0.05, 0.05, (height, width))
    
    # 5. Sumamos
    mapa_final = riesgo_base + ruido
    
    # 6. CLIP INTELIGENTE
    # Aseguramos que nada pase de 1.0 y nada baje de 0.0
    # IMPORTANTE: Esto significa que el borde derecho ya NO será todo 1.0.
    # Algunos pixeles serán 0.92, otros 0.98, otros 0.89.
    return np.clip(mapa_final, 0, 1.0)