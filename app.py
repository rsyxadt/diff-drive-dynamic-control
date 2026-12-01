import io
import json
import zipfile
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from sim_engine import RobotParams, ControlParams, SimConfig, run_simulation


# ---------------------------------------------------------------------
# PAGE CONFIG + STYLE
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Differential Drive | Control Lab | Rasya, Hafiz, Jeffry",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #0b1120;
    --panel: #111b2e;
    --panel2: #162238;
    --line: rgba(148,163,184,.17);
    --muted: #94a3b8;
    --text: #e5edf8;
    --cyan: #38bdf8;
    --green: #34d399;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: radial-gradient(circle at 78% 0%, #172943 0%, #0b1120 42%, #0b1120 100%); color: var(--text); }
[data-testid="stHeader"] { background: rgba(11,17,32,.78); }
[data-testid="stSidebar"] { background: #0e1829; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] * { color: #dce7f5; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1500px; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.025em; }
.hero {
    padding: 1.35rem 1.55rem; border: 1px solid var(--line); border-radius: 20px;
    background: linear-gradient(115deg, rgba(20,43,70,.96), rgba(17,27,46,.92));
    box-shadow: 0 16px 45px rgba(0,0,0,.18); margin-bottom: 1.1rem;
}
.eyebrow { color: #7dd3fc; font-size: .75rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }
.hero h1 { font-size: clamp(1.7rem, 3vw, 2.55rem); margin: .35rem 0 .25rem; color: #f8fafc; }
.hero p { color: #a9bad0; margin: 0; }
.section-head { margin: .4rem 0 .8rem; color: #e8f1fb; font-weight: 700; font-size: 1.12rem; }
.metric-card {
    background: linear-gradient(145deg, rgba(22,34,56,.98), rgba(15,26,44,.98));
    border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.05rem;
    min-height: 112px;
}
.metric-label { color: #9fb0c6; font-size: .78rem; font-weight: 600; }
.metric-value { color: #f8fafc; font-family: 'Space Grotesk'; font-size: 1.75rem; font-weight: 700; margin-top: .25rem; }
.metric-help { color: #7dd3fc; font-size: .73rem; margin-top: .15rem; }
.panel {
    background: rgba(17,27,46,.78); border: 1px solid var(--line);
    border-radius: 18px; padding: 1rem 1.1rem; margin-bottom: .8rem;
}
div[data-testid="stTabs"] button { font-weight: 600; }
.stButton > button, .stDownloadButton > button {
    border-radius: 10px; border: 1px solid rgba(125,211,252,.35);
    background: #12304a; color: #eaf7ff; font-weight: 600;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #38bdf8; color: white; background: #174365;
}
div[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; }
small, .muted { color: var(--muted); }
hr { border-color: var(--line); }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------
# SIDEBAR INPUTS
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🤖 Control Lab")
    st.caption("Differential-drive trajectory tracking |       Rasya, Hafiz, Jeffry")
    st.divider()

    st.markdown("### 01 · Skenario lintasan")
    traj_label = st.selectbox(
        "Jenis lintasan",
        ["Garis lurus", "Lingkaran", "Gelombang S", "Angka 8"],
    )
    traj_map = {
        "Garis lurus": "straight",
        "Lingkaran": "circle",
        "Gelombang S": "sinusoid",
        "Angka 8": "figure8",
    }
    traj_type = traj_map[traj_label]
    duration = st.slider("Durasi simulasi (s)", 5.0, 30.0, 10.0, 1.0)
    v_ref = st.slider("Kecepatan referensi (m/s)", 0.1, 1.0, 0.5, 0.05)
    circle_radius = 1.5
    if traj_type in ("circle", "figure8"):
        circle_radius = st.slider("Radius / skala lintasan (m)", 0.5, 3.0, 1.5, 0.1)

    st.divider()
    st.markdown("### 02 · Kondisi awal")
    x0 = st.number_input("Posisi X awal (m)", value=0.0, step=0.1)
    y0 = st.number_input("Posisi Y awal (m)", value=-0.4, step=0.1)
    theta0_deg = st.number_input("Orientasi awal (°)", value=30.0, step=5.0)

    st.divider()
    st.markdown("### 03 · Gangguan beban")
    dist_start = min(4.0, duration)
    dist_end = min(6.0, duration)
    dist_range = st.slider(
        "Waktu gangguan (s)", 0.0, float(duration),
        (float(dist_start), float(dist_end)), 0.5
    )
    tau_load_R = st.slider("Torsi beban kanan (N·m)", 0.0, 0.8, 0.3, 0.05)
    tau_load_L = st.slider("Torsi beban kiri (N·m)", 0.0, 0.8, 0.0, 0.05)

    st.divider()
    st.markdown("### 04 · Parameter kontroler")
    with st.expander("PI kecepatan roda", expanded=True):
        Kp = st.number_input("Kp", min_value=0.0, value=2.0, step=0.2)
        Ki = st.number_input("Ki", min_value=0.0, value=5.0, step=0.5)
    with st.expander("Kanayama", expanded=False):
        Kx = st.number_input("Kx", min_value=0.0, value=1.5, step=0.1)
        Ky = st.number_input("Ky", min_value=0.0, value=2.0, step=0.1)
        Ktheta = st.number_input("Kθ", min_value=0.0, value=2.0, step=0.1)

    with st.expander("Parameter robot & motor", expanded=False):
        robot = RobotParams(
            r=st.number_input("Radius roda (m)", min_value=0.001, value=0.05, step=0.005, format="%.3f"),
            L=st.number_input("Jarak antar roda (m)", min_value=0.001, value=0.30, step=0.01, format="%.3f"),
            m=st.number_input("Massa robot (kg)", min_value=0.01, value=5.0, step=0.5),
            I=st.number_input("Inersia robot (kg·m²)", min_value=0.001, value=0.15, step=0.01),
            V_max=st.number_input("Tegangan maksimum (V)", min_value=0.1, value=12.0, step=1.0),
            R=st.number_input("Resistansi jangkar (Ω)", min_value=0.001, value=2.0, step=0.1),
            La=st.number_input("Induktansi jangkar (H)", min_value=0.00001, value=0.005, step=0.001, format="%.5f"),
            Kt=st.number_input("Konstanta torsi (N·m/A)", min_value=0.0, value=0.1, step=0.01),
            Ke=st.number_input("Konstanta back-EMF (V·s/rad)", min_value=0.0, value=0.1, step=0.01),
            J=st.number_input("Inersia rotor (kg·m²)", min_value=0.0001, value=0.01, step=0.001, format="%.4f"),
            b=st.number_input("Gesekan viskos (N·m·s/rad)", min_value=0.0, value=0.005, step=0.001, format="%.4f"),
        )
    # Default robot jika expander belum pernah dibuka tetap terdefinisi.
    if "robot" not in locals():
        robot = RobotParams()

    ctrl = ControlParams(Kx=Kx, Ky=Ky, Ktheta=Ktheta, Kp=Kp, Ki=Ki)
    cfg = SimConfig(
        trajectory_type=traj_type,
        duration=duration,
        dt=0.005,
        v_ref=v_ref,
        circle_radius=circle_radius,
        x0=x0,
        y0=y0,
        theta0_deg=theta0_deg,
        dist_start=float(dist_range[0]),
        dist_end=float(dist_range[1]),
        tau_load_R=tau_load_R,
        tau_load_L=tau_load_L,
    )


# ---------------------------------------------------------------------
# RUN SIMULATION
# ---------------------------------------------------------------------
try:
    res = run_simulation(robot, ctrl, cfg)
except Exception as exc:
    st.error(f"Simulasi tidak dapat dijalankan: {exc}")
    st.stop()

m = res["metrics"]
has_disturbance = (tau_load_R > 0 or tau_load_L > 0) and dist_range[1] > dist_range[0]


# ---------------------------------------------------------------------
# HEADER + KPI
# ---------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">ROBOTICS · DYNAMIC CONTROL SIMULATOR</div>
  <h1>Simulasi Kendali Robot Differential-Drive</h1>
  <p>Model dinamik motor DC · Kontroler Kanayama · PI kecepatan roda · Integrasi RK4</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-head">Ringkasan performa simulasi</div>', unsafe_allow_html=True)

def metric_card(label, value, help_text):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-help">{help_text}</div></div>',
        unsafe_allow_html=True,
    )

k1, k2, k3, k4 = st.columns(4)
with k1:
    metric_card("RMSE POSISI", f'{m["rmse_pos_m"]:.4f} m', f'Maksimum {m["max_pos_m"]:.3f} m')
with k2:
    metric_card("RMSE ORIENTASI", f'{m["rmse_theta_deg"]:.2f}°', f'Maksimum {m["max_theta_deg"]:.2f}°')
with k3:
    metric_card("RMSE RODA KANAN", f'{m["rmse_wR_rads"]:.2f}', "rad/s · aktual vs referensi")
with k4:
    metric_card("RMSE RODA KIRI", f'{m["rmse_wL_rads"]:.2f}', "rad/s · aktual vs referensi")

st.write("")


# ---------------------------------------------------------------------
# ANIMATION
# ---------------------------------------------------------------------
st.markdown('<div class="section-head">01 · Live replay lintasan robot</div>', unsafe_allow_html=True)
stride = max(1, len(res["t"]) // 500)
indices = np.arange(0, len(res["t"]), stride)
if indices[-1] != len(res["t"]) - 1:
    indices = np.append(indices, len(res["t"]) - 1)

anim_data = {
    "t": res["t"][indices].round(4).tolist(),
    "x": res["x"][indices].round(4).tolist(),
    "y": res["y"][indices].round(4).tolist(),
    "theta": res["theta"][indices].round(4).tolist(),
    "wR": res["wR"][indices].round(3).tolist(),
    "wL": res["wL"][indices].round(3).tolist(),
    "x_ref": res["x_ref"][indices].round(4).tolist(),
    "y_ref": res["y_ref"][indices].round(4).tolist(),
    "L": robot.L,
}
anim_json = json.dumps(anim_data)

html_code = f"""
<div id="robot-sim" style="font-family:Arial,sans-serif;background:#0f1b2d;border:1px solid #2b3d55;border-radius:16px;padding:14px;color:#e5edf8;">
  <div style="display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin-bottom:12px;">
    <button id="playBtn">▶ Play</button>
    <button id="resetBtn">↺ Reset</button>
    <label style="font-size:13px;color:#b7c7db;">Playback
      <select id="speedSel"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
    </label>
    <input id="timeSlider" type="range" min="0" max="{len(anim_data['t'])-1}" value="0" style="flex:1;min-width:140px;accent-color:#38bdf8;">
    <span id="timeLabel" style="font:12px monospace;color:#9fb0c6;">0.00 s</span>
  </div>
  <canvas id="simCanvas" width="1100" height="510" style="display:block;width:100%;height:auto;background:#0b1423;border:1px solid #263850;border-radius:12px;"></canvas>
  <div id="readout" style="display:flex;gap:18px;flex-wrap:wrap;padding:10px 2px 0;font:12px monospace;color:#b8c9dd;"></div>
  <div style="display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:#9fb0c6;padding:8px 2px 0;">
    <span>━ <b style="color:#38bdf8">Aktual</b></span>
    <span>┄ <b style="color:#94a3b8">Referensi</b></span>
    <span>● <b style="color:#34d399">Robot</b></span>
  </div>
</div>
<style>
#robot-sim button,#robot-sim select{{background:#19334e;color:#e5edf8;border:1px solid #36516d;border-radius:8px;padding:7px 12px;font-weight:600;cursor:pointer}}
#robot-sim button:hover{{background:#21496c}}
</style>
<script>
(() => {{
const data={anim_json};
const root=document.getElementById("robot-sim");
const canvas=root.querySelector("#simCanvas"), ctx=canvas.getContext("2d");
const play=root.querySelector("#playBtn"), reset=root.querySelector("#resetBtn");
const speed=root.querySelector("#speedSel"), slider=root.querySelector("#timeSlider");
const label=root.querySelector("#timeLabel"), readout=root.querySelector("#readout");
let idx=0, playing=false, lastTs=null, raf=null;
const minX=Math.min(...data.x,...data.x_ref)-0.55, maxX=Math.max(...data.x,...data.x_ref)+0.55;
const minY=Math.min(...data.y,...data.y_ref)-0.55, maxY=Math.max(...data.y,...data.y_ref)+0.55;
const scale=Math.min((canvas.width-100)/Math.max(maxX-minX,1),(canvas.height-90)/Math.max(maxY-minY,1));
const ox=canvas.width/2-(minX+maxX)*scale/2, oy=canvas.height/2+(minY+maxY)*scale/2;
const px=(x,y)=>[ox+x*scale,oy-y*scale];
function linePath(xs,ys,end,color,width,dash=[]) {{
 ctx.beginPath();ctx.setLineDash(dash);ctx.strokeStyle=color;ctx.lineWidth=width;
 for(let i=0;i<=end;i++){{const p=px(xs[i],ys[i]);if(i===0)ctx.moveTo(...p);else ctx.lineTo(...p);}}
 ctx.stroke();ctx.setLineDash([]);
}}
function draw(){{
 ctx.clearRect(0,0,canvas.width,canvas.height);
 // Grid
 ctx.strokeStyle="rgba(148,163,184,.12)";ctx.lineWidth=1;
 const step=0.5;
 for(let x=Math.ceil(minX/step)*step;x<=maxX;x+=step){{const p=px(x,0)[0];ctx.beginPath();ctx.moveTo(p,0);ctx.lineTo(p,canvas.height);ctx.stroke();}}
 for(let y=Math.ceil(minY/step)*step;y<=maxY;y+=step){{const p=px(0,y)[1];ctx.beginPath();ctx.moveTo(0,p);ctx.lineTo(canvas.width,p);ctx.stroke();}}
 linePath(data.x_ref,data.y_ref,data.x_ref.length-1,"#8293a9",2,[7,7]);
 linePath(data.x,data.y,idx,"#38bdf8",3);
 const [rx,ry]=px(data.x[idx],data.y[idx]), th=data.theta[idx];
 ctx.save();ctx.translate(rx,ry);ctx.rotate(-th);
 const bodyL=Math.max(26,data.L*scale*0.9), bodyW=Math.max(18,bodyL*0.62);
 ctx.fillStyle="#0f766e";ctx.strokeStyle="#5eead4";ctx.lineWidth=2;
 ctx.beginPath();ctx.roundRect(-bodyL/2,-bodyW/2,bodyL,bodyW,7);ctx.fill();ctx.stroke();
 ctx.fillStyle="#111827";
 ctx.fillRect(-bodyL*.28,-bodyW/2-5,bodyL*.56,7);
 ctx.fillRect(-bodyL*.28,bodyW/2-2,bodyL*.56,7);
 ctx.strokeStyle="#fbbf24";ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(bodyL*.65,0);ctx.stroke();
 ctx.fillStyle="#fbbf24";ctx.beginPath();ctx.moveTo(bodyL*.78,0);ctx.lineTo(bodyL*.55,-6);ctx.lineTo(bodyL*.55,6);ctx.closePath();ctx.fill();
 ctx.restore();
 const start=px(data.x[0],data.y[0]), finish=px(data.x[idx],data.y[idx]);
 ctx.fillStyle="#34d399";ctx.beginPath();ctx.arc(start[0],start[1],6,0,Math.PI*2);ctx.fill();
 ctx.fillStyle="#f8fafc";ctx.font="13px Arial";ctx.fillText("START",start[0]+9,start[1]-9);
 ctx.fillStyle="#38bdf8";ctx.beginPath();ctx.arc(finish[0],finish[1],4,0,Math.PI*2);ctx.fill();
 slider.value=idx;label.textContent=data.t[idx].toFixed(2)+" / "+data.t[data.t.length-1].toFixed(2)+" s";
 readout.innerHTML=[
 "X: "+data.x[idx].toFixed(3)+" m","Y: "+data.y[idx].toFixed(3)+" m",
 "θ: "+(data.theta[idx]*180/Math.PI).toFixed(1)+"°",
 "ωR: "+data.wR[idx].toFixed(2)+" rad/s","ωL: "+data.wL[idx].toFixed(2)+" rad/s"
 ].map(x=>"<span>"+x+"</span>").join("");
}}
function stop(){{playing=false;play.textContent="▶ Play";lastTs=null;if(raf)cancelAnimationFrame(raf);}}
function tick(ts){{
 if(!playing)return;if(lastTs===null)lastTs=ts;
 const elapsed=(ts-lastTs)/1000*parseFloat(speed.value);lastTs=ts;
 const target=data.t[idx]+elapsed;
 while(idx<data.t.length-1 && data.t[idx]<target)idx++;
 draw();
 if(idx>=data.t.length-1){{stop();return;}}
 raf=requestAnimationFrame(tick);
}}
play.addEventListener("click",()=>{{if(playing){{stop();return;}}if(idx>=data.t.length-1)idx=0;playing=true;play.textContent="Ⅱ Pause";lastTs=null;raf=requestAnimationFrame(tick);}});
reset.addEventListener("click",()=>{{stop();idx=0;draw();}});
slider.addEventListener("input",e=>{{stop();idx=Number(e.target.value);draw();}});
draw();
}})();
</script>
"""
components.html(html_code, height=650, scrolling=False)


# ---------------------------------------------------------------------
# PLOTS
# ---------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "#111b2e",
    "axes.facecolor": "#111b2e",
    "axes.edgecolor": "#52647b",
    "axes.labelcolor": "#d8e4f2",
    "xtick.color": "#aabbd0",
    "ytick.color": "#aabbd0",
    "text.color": "#e5edf8",
    "grid.color": "#34465e",
    "legend.facecolor": "#17263c",
    "legend.edgecolor": "#34465e",
    "font.size": 9,
})


def make_plot_download(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf


def style_axes(ax):
    ax.grid(True, linestyle=":", alpha=0.45)
    for spine in ax.spines.values():
        spine.set_color("#52647b")


def add_disturbance(ax):
    if has_disturbance:
        ax.axvspan(dist_range[0], dist_range[1], color="#f59e0b", alpha=0.13, label="Gangguan beban")


tab_overview, tab_tracking, tab_motor, tab_data = st.tabs([
    "📍 Trajectory", "🎯 Tracking & Control", "⚡ Motor DC", "📦 Data & Report"
])

with tab_overview:
    st.markdown("#### Lintasan bidang XY · Aktual dibanding referensi")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(res["x_ref"], res["y_ref"], "--", color="#94a3b8", lw=2, label="Referensi")
    ax.plot(res["x"], res["y"], color="#38bdf8", lw=2.2, label="Aktual")
    ax.scatter(res["x"][0], res["y"][0], color="#34d399", s=55, zorder=5, label="Start")
    ax.scatter(res["x"][-1], res["y"][-1], color="#fb7185", s=55, zorder=5, label="Finish")
    ax.set_xlabel("Posisi X (m)"); ax.set_ylabel("Posisi Y (m)")
    ax.set_aspect("equal", adjustable="datalim"); style_axes(ax); ax.legend(ncol=4)
    st.pyplot(fig, use_container_width=True)
    st.download_button("⬇ Unduh grafik lintasan PNG", make_plot_download(fig), "trajectory_xy.png", "image/png")
    plt.close(fig)

    c1, c2, c3 = st.columns(3)
    c1.metric("Durasi", f"{duration:.1f} s")
    c2.metric("Jumlah sampel", f'{len(res["t"]):,}')
    c3.metric("Time step", "5 ms")

with tab_tracking:
    st.markdown("#### Error tracking terhadap waktu")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(res["t"], res["e_pos"], color="#fb7185", lw=1.8)
    add_disturbance(ax1); ax1.set_ylabel("Error posisi (m)"); style_axes(ax1); ax1.legend()
    ax2.plot(res["t"], res["e_theta_deg"], color="#c084fc", lw=1.8)
    add_disturbance(ax2); ax2.set_xlabel("Waktu (s)"); ax2.set_ylabel("Error orientasi (°)"); style_axes(ax2); ax2.legend()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    st.download_button("⬇ Unduh grafik tracking PNG", make_plot_download(fig), "tracking_error.png", "image/png")
    plt.close(fig)

    st.markdown("#### Kecepatan roda · Referensi vs aktual")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(res["t"], res["wR_ref"], "--", color="#38bdf8", alpha=.8, label="Kanan referensi")
    ax.plot(res["t"], res["wR"], color="#38bdf8", lw=1.8, label="Kanan aktual")
    ax.plot(res["t"], res["wL_ref"], "--", color="#34d399", alpha=.8, label="Kiri referensi")
    ax.plot(res["t"], res["wL"], color="#34d399", lw=1.8, label="Kiri aktual")
    add_disturbance(ax); ax.set_xlabel("Waktu (s)"); ax.set_ylabel("Kecepatan sudut (rad/s)")
    style_axes(ax); ax.legend(ncol=2); fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_motor:
    st.markdown("#### Respons elektrik motor DC")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(res["t"], res["iR"], color="#38bdf8", label="Arus kanan")
    ax1.plot(res["t"], res["iL"], color="#34d399", label="Arus kiri")
    add_disturbance(ax1); ax1.set_ylabel("Arus (A)"); style_axes(ax1); ax1.legend()
    ax2.plot(res["t"], res["VR"], color="#38bdf8", label="Tegangan kanan")
    ax2.plot(res["t"], res["VL"], color="#34d399", label="Tegangan kiri")
    add_disturbance(ax2); ax2.set_ylabel("Tegangan (V)"); ax2.set_xlabel("Waktu (s)")
    ax2.set_ylim(-robot.V_max * 1.12, robot.V_max * 1.12); style_axes(ax2); ax2.legend()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    st.download_button("⬇ Unduh grafik elektrik PNG", make_plot_download(fig), "motor_electrical.png", "image/png")
    plt.close(fig)

    st.markdown("#### Torsi elektromagnetik")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(res["t"], res["tauR"], color="#38bdf8", label="Torsi kanan")
    ax.plot(res["t"], res["tauL"], color="#34d399", label="Torsi kiri")
    add_disturbance(ax); ax.set_xlabel("Waktu (s)"); ax.set_ylabel("Torsi (N·m)")
    style_axes(ax); ax.legend(); fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    st.download_button("⬇ Unduh grafik torsi PNG", make_plot_download(fig), "motor_torque.png", "image/png")
    plt.close(fig)

    st.markdown("#### Daya listrik dan mekanik")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(res["t"], res["Pe_total"], color="#fbbf24", label="Daya listrik terminal total")
    ax.plot(res["t"], res["Pm_total"], color="#a78bfa", label="Daya mekanik elektromagnetik total")
    ax.axhline(0, color="#94a3b8", lw=.8, alpha=.6)
    ax.set_xlabel("Waktu (s)"); ax.set_ylabel("Daya (W)")
    style_axes(ax); ax.legend(); fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    st.download_button("⬇ Unduh grafik daya PNG", make_plot_download(fig), "motor_power.png", "image/png")
    plt.close(fig)

    c1, c2, c3 = st.columns(3)
    c1.metric("Arus puncak", f'{m["peak_current_A"]:.2f} A')
    c2.metric("Torsi puncak", f'{m["peak_torque_Nm"]:.3f} N·m')
    c3.metric("Energi listrik bersih", f'{res["energy_electrical_J"][-1]:.2f} J')

with tab_data:
    st.markdown("#### Indikator evaluasi")
    c1, c2, c3 = st.columns(3)
    c1.metric("ISE posisi", f'{m["ise_pos"]:.4f} m²·s')
    c2.metric("IAE posisi", f'{m["iae_pos"]:.4f} m·s')
    c3.metric("Settling time posisi", "Belum tercapai" if np.isnan(m["settling_time_pos_s"]) else f'{m["settling_time_pos_s"]:.2f} s')

    st.markdown("#### Ringkasan konfigurasi")
    config_df = pd.DataFrame([
        ["Lintasan", traj_label],
        ["Durasi", f"{duration:.2f} s"],
        ["Kecepatan referensi", f"{v_ref:.2f} m/s"],
        ["Kp / Ki", f"{Kp:.2f} / {Ki:.2f}"],
        ["Kx / Ky / Kθ", f"{Kx:.2f} / {Ky:.2f} / {Ktheta:.2f}"],
        ["Gangguan kanan / kiri", f"{tau_load_R:.2f} / {tau_load_L:.2f} N·m"],
        ["Rentang gangguan", f"{dist_range[0]:.2f}–{dist_range[1]:.2f} s"],
    ], columns=["Parameter", "Nilai"])
    st.dataframe(config_df, use_container_width=True, hide_index=True)

    # Semua array hasil numerik digabungkan ke CSV.
    export_columns = {
        key: value for key, value in res.items()
        if isinstance(value, np.ndarray) and value.ndim == 1 and len(value) == len(res["t"])
    }
    export_columns["e_theta_rad"] = np.deg2rad(res["e_theta_deg"])
    csv_buffer = io.StringIO()
    pd.DataFrame(export_columns).to_csv(csv_buffer, index=False)

    st.download_button(
        "⬇ Unduh seluruh data simulasi (CSV)",
        csv_buffer.getvalue().encode("utf-8"),
        file_name=f"diff_drive_{traj_type}_{datetime.now():%Y%m%d_%H%M%S}.csv",
        mime="text/csv",
        type="primary",
    )

    metrics_df = pd.DataFrame(
        [{"Metrik": key, "Nilai": value} for key, value in m.items()]
    )
    st.markdown("#### Seluruh metrik")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Catatan model: daya listrik dihitung sebagai V × i pada terminal motor, "
    "sedangkan daya mekanik dihitung sebagai τ elektromagnetik × ω. "
    "Hasil simulasi bergantung pada parameter model dan belum otomatis merepresentasikan "
    "motor fisik tanpa validasi terhadap datasheet atau pengukuran."
)
