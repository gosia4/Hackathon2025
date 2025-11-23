import streamlit as st
import requests
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# --- CONFIGURATION ---
# URL of your Backend (Update if using Ngrok)
API_URL = "http://127.0.0.1:5000/analyze"

# --- PAGE SETUP ---
st.set_page_config(page_title="BioSecure Command", layout="wide", page_icon="☣️")

st.title("☣️ BioSecure AI: Autonomous Containment System")
st.markdown("**Deep Reinforcement Learning (DQN) Risk Analysis**")

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Mission Configuration")
    
    st.subheader("🗺️ Field Dimensions")
    width = st.slider("Width (meters)", 500, 2000, 1000, step=100)
    height = st.slider("Height (meters)", 500, 2000, 500, step=100)
    
    st.divider()
    
    st.subheader("💰 Budget Control")
    budget = st.slider("Max Tests Allowed", 10, 100, 50)
    
    st.info(f"Cost per Test: 100€ | Max Budget: {budget*100}€")
    
    run_btn = st.button("🚀 RUN AI SCAN", type="primary", use_container_width=True)

# --- MAIN LOGIC ---
if run_btn:
    with st.spinner('🛰️ Satellite scanning... Processing Risk Matrix...'):
        try:
            # 1. CALL API
            payload = { "width": width, "height": height, "budget": budget }
            response = requests.post(API_URL, json=payload)
            
            if response.status_code == 200:
                data = response.json()
                
                raw_map = np.array(data['generated_map'])
                plan = data['plan']
                roi = data['total_roi']
                tests_done = data['total_tests']
                stop_reason = data.get('stop_reason', 'N/A')
                
                # 2. METRICS
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Net Savings (ROI)", f"€{roi}", delta="Positive")
                col2.metric("Tests Executed", f"{tests_done} / {budget}")
                col3.metric("Contamination Clusters", f"{len(plan)}")
                col4.metric("Mission Status", "Complete", delta_color="off")

                # 3. VISUALIZATION (MATPLOTLIB)
                st.subheader(f"📍 Tactical Intervention Map ({width}x{height}m)")
                
                # Dynamic Figure Size
                ratio = width / height
                fig_width = 12
                fig_height = 12 / ratio if ratio > 1 else 8
                
                fig, ax = plt.subplots(figsize=(fig_width, fig_height))
                
                # A. HEATMAP
                im = ax.imshow(raw_map, cmap='RdYlGn_r', origin='upper', 
                          extent=[0, width, height, 0], vmin=0, vmax=1, aspect='auto')
                cbar = plt.colorbar(im)
                cbar.set_label('Risk Probability (0.0 - 1.0)')
                
                # B. --- HIGH DENSITY GRID (The "Technical Look") ---
                # We draw a line every 20 meters to simulate high resolution cells
                VISUAL_GRID_STEP = 20 
                
                # Minor Ticks (The Grid Lines)
                ax.xaxis.set_minor_locator(ticker.MultipleLocator(VISUAL_GRID_STEP))
                ax.yaxis.set_minor_locator(ticker.MultipleLocator(VISUAL_GRID_STEP))
                
                # Major Ticks (The Numbers) - Only every 100m to keep it clean
                ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
                ax.yaxis.set_major_locator(ticker.MultipleLocator(100))
                
                # Draw the grid
                ax.grid(which='minor', color='white', linestyle='-', linewidth=0.1, alpha=0.2)
                ax.grid(which='major', color='white', linestyle='-', linewidth=0.3, alpha=0.4)

                # C. PLOT PATH
                x_coords = [p['coords']['x'] for p in plan]
                y_coords = [p['coords']['y'] for p in plan]
                
                ax.plot(x_coords, y_coords, c='cyan', linestyle=':', linewidth=1, alpha=0.7)
                ax.scatter(x_coords, y_coords, c='blue', s=50, marker='s', edgecolors='white', zorder=5, label='Test')
                
                if x_coords:
                    ax.scatter([x_coords[-1]], [y_coords[-1]], c='black', s=150, marker='X', zorder=10, label='STOP')

                # D. LABELS
                # Label every 2nd point to avoid clutter
                for i, p in enumerate(plan):
                    if i==0 or i==len(plan)-1 or i%2==0:
                        ax.text(p['coords']['x'] + 8, p['coords']['y'] - 8, str(p['id']), 
                                color='white', fontsize=7, fontweight='bold', ha='center', va='center',
                                bbox=dict(facecolor='black', alpha=0.5, edgecolor='none', boxstyle='round,pad=0.1'))

                ax.set_xlabel("Distance (Meters)")
                ax.set_ylabel("Distance (Meters)")
                ax.set_title(f"Auto-Termination Reason: {stop_reason}", fontsize=10)
                ax.legend(loc="lower left")
                
                st.pyplot(fig)
                
                # --- 4. AUDIT LOGS ---
                with st.expander("📋 Mission Audit Log (JSON Data)"):
                    for p in plan:
                        st.text(f"[STEP {p['id']}] 📍 ({p['coords']['x']}, {p['coords']['y']}) | Conf: {p['stats']['confidence']}% | ROI: +{p['stats']['roi']}€ | {p['justification']}")
                
            else:
                st.error(f"Server Error: {response.text}")
                
        except Exception as e:
            st.error(f"Connection Error. Is 'backend.py' running? Details: {e}")
else:
    st.info("👈 Configure mission parameters and press RUN to start simulation.")