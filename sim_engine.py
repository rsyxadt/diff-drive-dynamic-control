import numpy as np
from dataclasses import dataclass
from typing import Literal, Dict, Any, Tuple


@dataclass
class RobotParams:
    # Geometri dan dinamika robot
    r: float = 0.05
    L: float = 0.30
    m: float = 5.0
    I: float = 0.15

    # Parameter motor DC
    V_max: float = 12.0
    R: float = 2.0
    La: float = 0.005
    Kt: float = 0.1
    Ke: float = 0.1
    J: float = 0.01
    b: float = 0.005


@dataclass
class ControlParams:
    # Kontroler Kanayama
    Kx: float = 1.5
    Ky: float = 2.0
    Ktheta: float = 2.0

    # Kontroler PI roda
    Kp: float = 2.0
    Ki: float = 5.0


@dataclass
class SimConfig:
    trajectory_type: Literal["straight", "circle", "sinusoid", "figure8"] = "straight"
    duration: float = 10.0
    dt: float = 0.005
    v_ref: float = 0.5
    circle_radius: float = 1.5
    x0: float = 0.0
    y0: float = -0.4
    theta0_deg: float = 30.0
    dist_start: float = 4.0
    dist_end: float = 6.0
    tau_load_R: float = 0.0
    tau_load_L: float = 0.0


def wrap_to_pi(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def validate_config(robot: RobotParams, ctrl: ControlParams, cfg: SimConfig) -> None:
    for name in ("r", "L", "m", "I", "V_max", "R", "La", "J"):
        value = getattr(robot, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Parameter robot {name} harus lebih besar dari nol.")
    for name in ("Kt", "Ke", "b"):
        value = getattr(robot, name)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Parameter robot {name} tidak boleh negatif.")
    for name in ("Kx", "Ky", "Ktheta", "Kp", "Ki"):
        value = getattr(ctrl, name)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Gain {name} tidak boleh negatif.")
    if cfg.duration <= 0 or cfg.dt <= 0:
        raise ValueError("Durasi dan time step harus lebih besar dari nol.")
    if cfg.v_ref < 0 or cfg.circle_radius <= 0:
        raise ValueError("Kecepatan tidak boleh negatif dan radius harus positif.")
    if not 0 <= cfg.dist_start <= cfg.dist_end <= cfg.duration:
        raise ValueError("Rentang gangguan harus berada di dalam durasi simulasi.")


def get_reference(t: float, cfg: SimConfig) -> Tuple[float, float, float, float, float]:
    """Menghasilkan x_ref, y_ref, theta_ref, v_ref, omega_ref."""
    v = float(cfg.v_ref)

    if cfg.trajectory_type == "straight":
        return v * t, 0.0, 0.0, v, 0.0

    if cfg.trajectory_type == "circle":
        radius = max(cfg.circle_radius, 0.1)
        omega = v / radius
        x = radius * np.sin(omega * t)
        y = radius * (1.0 - np.cos(omega * t))
        theta = wrap_to_pi(omega * t)
        return float(x), float(y), float(theta), v, float(omega)

    if cfg.trajectory_type == "sinusoid":
        amplitude, wave_number = 0.8, 0.8
        x = v * t
        y = amplitude * np.sin(wave_number * x)
        dydx = amplitude * wave_number * np.cos(wave_number * x)
        d2ydx2 = -amplitude * wave_number**2 * np.sin(wave_number * x)
        theta = wrap_to_pi(np.arctan2(dydx, 1.0))
        path_speed = v * np.sqrt(1.0 + dydx**2)
        omega = v * d2ydx2 / (1.0 + dydx**2)
        return float(x), float(y), float(theta), float(path_speed), float(omega)

    # Figure-8
    radius = max(cfg.circle_radius, 0.5)
    w0 = v / radius
    x = radius * np.sin(w0 * t)
    y = 0.5 * radius * np.sin(2.0 * w0 * t)
    dx = radius * w0 * np.cos(w0 * t)
    dy = radius * w0 * np.cos(2.0 * w0 * t)
    ddx = -radius * w0**2 * np.sin(w0 * t)
    ddy = -2.0 * radius * w0**2 * np.sin(2.0 * w0 * t)
    theta = wrap_to_pi(np.arctan2(dy, dx))
    path_speed = float(np.hypot(dx, dy))
    denom = max(dx**2 + dy**2, 1e-12)
    omega = (dx * ddy - dy * ddx) / denom
    return float(x), float(y), float(theta), path_speed, float(omega)


def _trapz(y: np.ndarray, t: np.ndarray) -> float:
    """Integral metode trapesium tanpa bergantung pada API NumPy tertentu."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    if y.size != t.size:
        raise ValueError("Panjang data y dan waktu t harus sama.")
    if y.size < 2:
        return 0.0
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(t)))


def _cumtrapz(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Integral kumulatif metode trapesium; hasil memiliki panjang sama."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    if y.size != t.size:
        raise ValueError("Panjang data y dan waktu t harus sama.")
    if y.size < 2:
        return np.zeros_like(y, dtype=float)
    increments = 0.5 * (y[:-1] + y[1:]) * np.diff(t)
    return np.concatenate(([0.0], np.cumsum(increments)))


def run_simulation(robot: RobotParams, ctrl: ControlParams, cfg: SimConfig) -> Dict[str, Any]:
    validate_config(robot, ctrl, cfg)

    # Includi sempre il tempo finale e usa il passo effettivo anche sull'ultimo intervallo.
    n_steps = int(np.ceil(cfg.duration / cfg.dt)) + 1
    t = np.minimum(np.arange(n_steps, dtype=float) * cfg.dt, cfg.duration)
    t[-1] = cfg.duration

    M11 = robot.J + robot.m * robot.r**2 / 4.0 + robot.I * robot.r**2 / robot.L**2
    M12 = robot.m * robot.r**2 / 4.0 - robot.I * robot.r**2 / robot.L**2
    M = np.array([[M11, M12], [M12, M11]], dtype=float)
    if np.linalg.det(M) <= 0:
        raise ValueError("Matriks inersia tidak valid.")
    M_inv = np.linalg.inv(M)

    # State: x, y, theta, omega_R, omega_L, i_R, i_L
    state = np.array([
        cfg.x0, cfg.y0, np.deg2rad(cfg.theta0_deg), 0.0, 0.0, 0.0, 0.0
    ], dtype=float)
    int_R = 0.0
    int_L = 0.0

    names = [
        "x", "y", "theta", "wR", "wL", "iR", "iL",
        "x_ref", "y_ref", "theta_ref", "v_ref", "omega_ref",
        "wR_ref", "wL_ref", "VR", "VL", "tau_load_R", "tau_load_L",
        "tauR", "tauL", "PeR", "PeL", "PmR", "PmL"
    ]
    hist = {name: np.zeros(n_steps, dtype=float) for name in names}

    def dynamics(s, v_r, v_l, load_r, load_l):
        _, _, th, wr, wl, ir, il = s
        v = robot.r * (wr + wl) / 2.0
        omega = robot.r * (wr - wl) / robot.L
        dx = v * np.cos(th)
        dy = v * np.sin(th)
        dth = omega
        dir_ = (v_r - robot.R * ir - robot.Ke * wr) / robot.La
        dil_ = (v_l - robot.R * il - robot.Ke * wl) / robot.La
        tau_r = robot.Kt * ir
        tau_l = robot.Kt * il
        dw = M_inv @ np.array([
            tau_r - robot.b * wr - load_r,
            tau_l - robot.b * wl - load_l
        ])
        return np.array([dx, dy, dth, dw[0], dw[1], dir_, dil_])

    for k, tk in enumerate(t):
        x, y, theta, wr, wl, ir, il = state
        xr, yr, tr, vr, omegar = get_reference(tk, cfg)

        # Error posisi dalam kerangka koordinat robot.
        dxg, dyg = xr - x, yr - y
        ex = np.cos(theta) * dxg + np.sin(theta) * dyg
        ey = -np.sin(theta) * dxg + np.cos(theta) * dyg
        eth = wrap_to_pi(tr - theta)

        v_cmd = vr * np.cos(eth) + ctrl.Kx * ex
        omega_cmd = omegar + vr * (ctrl.Ky * ey + ctrl.Ktheta * np.sin(eth))
        wr_ref = (v_cmd + robot.L * omega_cmd / 2.0) / robot.r
        wl_ref = (v_cmd - robot.L * omega_cmd / 2.0) / robot.r

        ew_r, ew_l = wr_ref - wr, wl_ref - wl
        vr_unsat = ctrl.Kp * ew_r + ctrl.Ki * int_R
        vl_unsat = ctrl.Kp * ew_l + ctrl.Ki * int_L
        voltage_r = float(np.clip(vr_unsat, -robot.V_max, robot.V_max))
        voltage_l = float(np.clip(vl_unsat, -robot.V_max, robot.V_max))

        if cfg.dist_start <= tk <= cfg.dist_end:
            load_r, load_l = cfg.tau_load_R, cfg.tau_load_L
        else:
            load_r, load_l = 0.0, 0.0

        tau_r, tau_l = robot.Kt * ir, robot.Kt * il
        values = {
            "x": x, "y": y, "theta": wrap_to_pi(theta), "wR": wr, "wL": wl,
            "iR": ir, "iL": il, "x_ref": xr, "y_ref": yr,
            "theta_ref": tr, "v_ref": vr, "omega_ref": omegar,
            "wR_ref": wr_ref, "wL_ref": wl_ref,
            "VR": voltage_r, "VL": voltage_l,
            "tau_load_R": load_r, "tau_load_L": load_l,
            "tauR": tau_r, "tauL": tau_l,
            "PeR": voltage_r * ir, "PeL": voltage_l * il,
            "PmR": tau_r * wr, "PmL": tau_l * wl,
        }
        for key, value in values.items():
            hist[key][k] = value

        if k < n_steps - 1:
            h = t[k + 1] - tk

            # Conditional-integration anti-windup.
            if abs(vr_unsat) <= robot.V_max or vr_unsat * ew_r < 0:
                int_R += ew_r * h
            if abs(vl_unsat) <= robot.V_max or vl_unsat * ew_l < 0:
                int_L += ew_l * h

            # Gangguan dianggap konstan selama satu interval integrasi.
            k1 = dynamics(state, voltage_r, voltage_l, load_r, load_l)
            k2 = dynamics(state + 0.5 * h * k1, voltage_r, voltage_l, load_r, load_l)
            k3 = dynamics(state + 0.5 * h * k2, voltage_r, voltage_l, load_r, load_l)
            k4 = dynamics(state + h * k3, voltage_r, voltage_l, load_r, load_l)
            state = state + h / 6.0 * (k1 + 2*k2 + 2*k3 + k4)

    e_pos = np.hypot(hist["x_ref"] - hist["x"], hist["y_ref"] - hist["y"])
    e_theta = np.array([
        wrap_to_pi(a - b) for a, b in zip(hist["theta_ref"], hist["theta"])
    ])
    e_wR = hist["wR_ref"] - hist["wR"]
    e_wL = hist["wL_ref"] - hist["wL"]

    pe_total = hist["PeR"] + hist["PeL"]
    pm_total = hist["PmR"] + hist["PmL"]
    energy_electrical = _cumtrapz(pe_total, t)
    energy_mechanical = _cumtrapz(pm_total, t)

    # Settling time posisi: terakhir kali error melewati toleransi 5 cm.
    outside = np.flatnonzero(e_pos > 0.05)
    if len(outside) == 0:
        settling = 0.0
    elif outside[-1] == len(t) - 1:
        settling = float("nan")  # Belum settling sampai akhir simulasi.
    else:
        settling = float(t[outside[-1] + 1])

    metrics = {
        "rmse_pos_m": float(np.sqrt(np.mean(e_pos**2))),
        "max_pos_m": float(np.max(e_pos)),
        "rmse_theta_deg": float(np.rad2deg(np.sqrt(np.mean(e_theta**2)))),
        "max_theta_deg": float(np.rad2deg(np.max(np.abs(e_theta)))),
        "rmse_wR_rads": float(np.sqrt(np.mean(e_wR**2))),
        "rmse_wL_rads": float(np.sqrt(np.mean(e_wL**2))),
        "ise_pos": float(_trapz(e_pos**2, t)),
        "ise_theta": float(_trapz(e_theta**2, t)),
        "iae_pos": float(_trapz(np.abs(e_pos), t)),
        "iae_theta": float(_trapz(np.abs(e_theta), t)),
        "settling_time_pos_s": settling,
        "peak_current_A": float(max(np.max(np.abs(hist["iR"])), np.max(np.abs(hist["iL"])))),
        "peak_torque_Nm": float(max(np.max(np.abs(hist["tauR"])), np.max(np.abs(hist["tauL"])))),
    }

    result = dict(hist)
    result.update({
        "t": t,
        "e_pos": e_pos,
        "e_theta_deg": np.rad2deg(e_theta),
        "e_wR": e_wR,
        "e_wL": e_wL,
        "Pe_total": pe_total,
        "Pm_total": pm_total,
        "energy_electrical_J": energy_electrical,
        "energy_mechanical_J": energy_mechanical,
        "metrics": metrics,
    })
    return result
