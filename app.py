import io
import json
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
from sim_engine import RobotParams, ControlParams, SimConfig, run_simulation

st.set_page_config(
    page_title="Simulasi Kendali Robot Differential-Drive",
    layout="wide",
)

st.title("Simulasi Kendali Pelacakan Lintasan Robot Differential-Drive")
st.caption(
    "Model Dinamik + Motor DC | Kontroler Kinematik (Kanayama) + Kontroler PI Kecepatan Roda"
)

# --- Sidebar ---
st.sidebar.header("1. Skenario Lintasan")
traj_label = st.sidebar.selectbox(
    "Jenis Lintasan",
    ["Garis Lurus", "Lingkaran", "Gelombang S (Belok Kiri-Kanan)", "Angka 8 (Figure-8)"],
)
traj_map = {
    "Garis Lurus": "straight",
    "Lingkaran": "circle",
    "Gelombang S (Belok Kiri-Kanan)": "sinusoid",
    "Angka 8 (Figure-8)": "figure8",
}
traj_type = traj_map[traj_label]

duration = st.sidebar.slider("Durasi Simulasi (s)", 5.0, 25.0, 10.0, 1.0)
v_ref = st.sidebar.slider("Kecepatan Linier Referensi (m/s)", 0.2, 1.0, 0.5, 0.05)
circle_radius = 1.5
if traj_type in ("circle", "figure8"):
    circle_radius = st.sidebar.slider("Radius / Skala Lintasan (m)", 0.5, 3.0, 1.5, 0.1)

st.sidebar.header("2. Kondisi Awal Robot")
x0 = st.sidebar.number_input("x0 (m)", value=0.0, step=0.1)
y0 = st.sidebar.number_input("y0 (m)", value=-0.4, step=0.1)
theta0_deg = st.sidebar.number_input("theta0 (derajat)", value=30.0, step=5.0)

st.sidebar.header("3. Gangguan Beban (Load)")
dist_range = st.sidebar.slider("Rentang Waktu Gangguan (s)", 0.0, duration, (4.0, 6.0), 0.5)
tau_load_R = st.sidebar.slider("Torsi Beban Roda Kanan (N.m)", 0.0, 0.8, 0.3, 0.05)
tau_load_L = st.sidebar.slider("Torsi Beban Roda Kiri (N.m)", 0.0, 0.8, 0.0, 0.05)

st.sidebar.header("4. Parameter Kontroler")
with st.sidebar.expander("Kontroler PI Kecepatan Roda (Default Awal)", expanded=True):
    Kp = st.number_input("Kp", value=2.0, min_value=0.0, step=0.2)
    Ki = st.number_input("Ki", value=5.0, min_value=0.0, step=0.5)

with st.sidebar.expander("Kontroler Kinematik (Kanayama)"):
    Kx = st.number_input("Kx", value=1.5, min_value=0.0, step=0.1)
    Ky = st.number_input("Ky", value=2.0, min_value=0.0, step=0.1)
    Ktheta = st.number_input("Ktheta", value=2.0, min_value=0.0, step=0.1)

# Jalankan simulasi
robot = RobotParams()
ctrl = ControlParams(Kx=Kx, Ky=Ky, Ktheta=Ktheta, Kp=Kp, Ki=Ki)
cfg = SimConfig(
    trajectory_type=traj_type,
    duration=duration,
    v_ref=v_ref,
    circle_radius=circle_radius,
    x0=x0,
    y0=y0,
    theta0_deg=theta0_deg,
    dist_start=dist_range[0],
    dist_end=dist_range[1],
    tau_load_R=tau_load_R,
    tau_load_L=tau_load_L,
)

res = run_simulation(robot, ctrl, cfg)
m = res["metrics"]

# --- KPI Metrik ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("RMSE Posisi", f"{m['rmse_pos_m']:.4f} m", f"Max: {m['max_pos_m']:.4f} m")
col2.metric("RMSE Orientasi", f"{m['rmse_theta_deg']:.2f} deg", f"Max: {m['max_theta_deg']:.2f} deg")
col3.metric("RMSE Kec. Roda Kanan", f"{m['rmse_wR_rads']:.3f} rad/s")
col4.metric("RMSE Kec. Roda Kiri", f"{m['rmse_wL_rads']:.3f} rad/s")

# --- Animasi 2D Top-Down ---
st.subheader("0. Animasi Pergerakan Robot (2D Top-Down)")
stride = max(1, len(res["t"]) // 400)
anim_data = {
    "t": res["t"][::stride].round(3).tolist(),
    "x": res["x"][::stride].round(4).tolist(),
    "y": res["y"][::stride].round(4).tolist(),
    "theta": res["theta"][::stride].round(4).tolist(),
    "wR": res["wR"][::stride].round(2).tolist(),
    "wL": res["wL"][::stride].round(2).tolist(),
    "x_ref": res["x_ref"][::stride].round(4).tolist(),
    "y_ref": res["y_ref"][::stride].round(4).tolist(),
    "L": robot.L,
    "r": robot.r,
}
anim_json = json.dumps(anim_data)

html_code = f"""
<div style="font-family: sans-serif; border: 1px solid #ddd; border-radius: 8px; padding: 12px; background: #fafafa;">
  <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 10px;">
    <button id="playBtn" style="padding: 6px 14px; cursor: pointer; font-weight: bold;">Play</button>
    <button id="resetBtn" style="padding: 6px 12px; cursor: pointer;">Reset</button>
    <label>Kecepatan:
      <select id="speedSel" style="padding: 4px;">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
      </select>
    </label>
    <input id="timeSlider" type="range" min="0" max="{len(anim_data['t'])-1}" value="0" style="flex: 1; min-width: 150px;">
    <span id="timeLabel" style="font-family: monospace; font-size: 13px;">0.00 / {anim_data['t'][-1]:.2f} s</span>
  </div>
  <canvas id="simCanvas" width="760" height="360" style="width: 100%; height: auto; background: #ffffff; border: 1px solid #ccc; border-radius: 4px;"></canvas>
  <div id="readout" style="margin-top: 8px; font-family: monospace; font-size: 13px; color: #333;">
    x: 0.00 m | y: 0.00 m | theta: 0.0 deg | wL: 0.00 rad/s | wR: 0.00 rad/s
  </div>
</div>

<script>
const data = {anim_json};
const canvas = document.getElementById("simCanvas");
const ctx = canvas.getContext("2d");
const playBtn = document.getElementById("playBtn");
const resetBtn = document.getElementById("resetBtn");
const speedSel = document.getElementById("speedSel");
const timeSlider = document.getElementById("timeSlider");
const timeLabel = document.getElementById("timeLabel");
const readout = document.getElementById("readout");

let idx = 0;
let playing = false;
let lastTs = null;

// Hitung bounding box 1:1
const allX = data.x.concat(data.x_ref);
const allY = data.y.concat(data.y_ref);
const minX = Math.min(...allX) - 0.6;
const maxX = Math.max(...allX) + 0.6;
const minY = Math.min(...allY) - 0.6;
const maxY = Math.max(...allY) + 0.6;
const spanX = Math.max(maxX - minX, 1.0);
const spanY = Math.max(maxY - minY, 1.0);
const scale = Math.min((canvas.width - 40) / spanX, (canvas.height - 40) / spanY);
const cx = canvas.width / 2 - ((minX + maxX) / 2) * scale;
const cy = canvas.height / 2 + ((minY + maxY) / 2) * scale;

function toPx(x, y) {{
  return [cx + x * scale, cy - y * scale];
}}

function draw() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Grid ringan
  ctx.strokeStyle = "#f0f0f0";
  ctx.lineWidth = 1;
  for (let gx = Math.floor(minX); gx <= Math.ceil(maxX); gx += 0.5) {{
    const [px, _] = toPx(gx, 0);
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, canvas.height); ctx.stroke();
  }}
  for (let gy = Math.floor(minY); gy <= Math.ceil(maxY); gy += 0.5) {{
    const [_, py] = toPx(0, gy);
    ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(canvas.width, py); ctx.stroke();
  }}

  // Lintasan referensi (putus-putus)
  ctx.save();
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = "#555";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let i = 0; i < data.x_ref.length; i++) {{
    const [px, py] = toPx(data.x_ref[i], data.y_ref[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.stroke();
  ctx.restore();

  // Jejak aktual sampai idx
  ctx.strokeStyle = "#1f77b4";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let i = 0; i <= idx; i++) {{
    const [px, py] = toPx(data.x[i], data.y[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.stroke();

  // Gambar robot di posisi idx
  const rx = data.x[idx];
  const ry = data.y[idx];
  const th = data.theta[idx];
  const [rpx, rpy] = toPx(rx, ry);

  ctx.save();
  ctx.translate(rpx, rpy);
  ctx.rotate(-th);

  const bodyR = Math.max(10, (data.L / 2) * scale);
  // Bodi robot (lingkaran)
  ctx.fillStyle = "rgba(31, 119, 180, 0.25)";
  ctx.strokeStyle = "#1f77b4";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(0, 0, bodyR, 0, 2 * Math.PI);
  ctx.fill();
  ctx.stroke();

  // Roda kiri & kanan
  ctx.fillStyle = "#222";
  const wLen = bodyR * 0.7;
  const wThick = Math.max(4, bodyR * 0.25);
  ctx.fillRect(-wLen / 2, -bodyR - wThick / 2, wLen, wThick);
  ctx.fillRect(-wLen / 2, bodyR - wThick / 2, wLen, wThick);

  // Panah arah hadap (heading)
  ctx.strokeStyle = "#d62728";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(bodyR * 1.15, 0);
  ctx.stroke();
  ctx.restore();

  // Update label & readout
  timeSlider.value = idx;
  timeLabel.textContent = `${{data.t[idx].toFixed(2)}} / ${{data.t[data.t.length - 1].toFixed(2)}} s`;
  const deg = (th * 180 / Math.PI).toFixed(1);
  readout.textContent = `x: ${{rx.toFixed(2)}} m | y: ${{ry.toFixed(2)}} m | theta: ${{deg}} deg | wL: ${{data.wL[idx].toFixed(2)}} rad/s | wR: ${{data.wR[idx].toFixed(2)}} rad/s`;
}}

function step(ts) {{
  if (!playing) return;
  if (lastTs === null) lastTs = ts;
  const dtReal = (ts - lastTs) / 1000.0;
  lastTs = ts;
  const speed = parseFloat(speedSel.value);
  const targetT = data.t[idx] + dtReal * speed;
  while (idx < data.t.length - 1 && data.t[idx] < targetT) {{
    idx++;
  }}
  draw();
  if (idx >= data.t.length - 1) {{
    playing = false;
    playBtn.textContent = "Play";
    lastTs = null;
    return;
  }}
  requestAnimationFrame(step);
}}

playBtn.addEventListener("click", () => {{
  if (idx >= data.t.length - 1) idx = 0;
  playing = !playing;
  playBtn.textContent = playing ? "Pause" : "Play";
  lastTs = null;
  if (playing) requestAnimationFrame(step);
}});

resetBtn.addEventListener("click", () => {{
  playing = false;
  playBtn.textContent = "Play";
  idx = 0;
  lastTs = null;
  draw();
}});

timeSlider.addEventListener("input", (e) => {{
  playing = false;
  playBtn.textContent = "Play";
  idx = parseInt(e.target.value, 10);
  draw();
}});

draw();
</script>
"""
components.html(html_code, height=470)


def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf


# --- Grafik 1: Lintasan XY ---
st.subheader("1. Lintasan Bidang XY (Aktual vs Referensi)")
fig1, ax1 = plt.subplots(figsize=(7, 5))
ax1.plot(res["x_ref"], res["y_ref"], "k--", linewidth=1.8, label="Referensi")
ax1.plot(res["x"], res["y"], "b-", linewidth=2.0, label="Aktual")
ax1.scatter([res["x"][0]], [res["y"][0]], color="green", zorder=5, label="Start Aktual")
ax1.scatter([res["x"][-1]], [res["y"][-1]], color="red", zorder=5, label="Finish Aktual")
ax1.set_xlabel("X (m)")
ax1.set_ylabel("Y (m)")
ax1.set_aspect("equal", adjustable="datalim")
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend()
st.pyplot(fig1)
st.download_button("Unduh Grafik Lintasan (PNG)", fig_to_bytes(fig1), "lintasan_xy.png", "image/png")

# --- Grafik 2: Tracking Error Posisi & Orientasi ---
st.subheader("2. Evaluasi Tracking Error Posisi dan Orientasi")
fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
ax2a.plot(res["t"], res["e_pos"], "r-", linewidth=1.6)
ax2a.axvspan(dist_range[0], dist_range[1], color="orange", alpha=0.18, label="Gangguan Beban")
ax2a.set_ylabel("Error Posisi (m)")
ax2a.grid(True, linestyle=":", alpha=0.6)
ax2a.legend()

ax2b.plot(res["t"], res["e_theta_deg"], "m-", linewidth=1.6)
ax2b.axvspan(dist_range[0], dist_range[1], color="orange", alpha=0.18, label="Gangguan Beban")
ax2b.set_xlabel("Waktu (s)")
ax2b.set_ylabel("Error Orientasi (deg)")
ax2b.grid(True, linestyle=":", alpha=0.6)
ax2b.legend()
st.pyplot(fig2)
st.download_button("Unduh Grafik Error Posisi & Orientasi (PNG)", fig_to_bytes(fig2), "error_posisi_orientasi.png", "image/png")

# --- Grafik 3: Kecepatan Roda & Tegangan Motor DC ---
st.subheader("3. Kecepatan Roda (Aktual vs Referensi) dan Tegangan Motor DC")
fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax3a.plot(res["t"], res["wR_ref"], "b--", alpha=0.7, label="wR Ref")
ax3a.plot(res["t"], res["wR"], "b-", linewidth=1.6, label="wR Aktual")
ax3a.plot(res["t"], res["wL_ref"], "g--", alpha=0.7, label="wL Ref")
ax3a.plot(res["t"], res["wL"], "g-", linewidth=1.6, label="wL Aktual")
ax3a.axvspan(dist_range[0], dist_range[1], color="orange", alpha=0.18)
ax3a.set_ylabel("Kecepatan Roda (rad/s)")
ax3a.grid(True, linestyle=":", alpha=0.6)
ax3a.legend(ncol=2)

ax3b.plot(res["t"], res["VR"], "b-", linewidth=1.5, label="Tegangan Kanan (V_R)")
ax3b.plot(res["t"], res["VL"], "g-", linewidth=1.5, label="Tegangan Kiri (V_L)")
ax3b.axvspan(dist_range[0], dist_range[1], color="orange", alpha=0.18, label="Gangguan Beban")
ax3b.set_xlabel("Waktu (s)")
ax3b.set_ylabel("Tegangan Motor (V)")
ax3b.set_ylim(-13.5, 13.5)
ax3b.grid(True, linestyle=":", alpha=0.6)
ax3b.legend()
st.pyplot(fig3)
st.download_button("Unduh Grafik Kecepatan & Tegangan (PNG)", fig_to_bytes(fig3), "kecepatan_dan_tegangan.png", "image/png")
