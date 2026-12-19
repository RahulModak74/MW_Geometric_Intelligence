"""
mw_framework.datasets
=====================
Small synthetic datasets generated FROM PHYSICS, so every example runs
offline in minutes. Each returns pandas DataFrames.

WHY synthetic?
    You can only check a detector against ground truth you control.
    Each generator knows the true law, so you can see exactly what MW
    learns, what it catches, and where it fails. Swap in real data later.

Conventions: `normal` = data obeying the physics; `anomaly` = labelled
departures, with an `anomaly_type` column describing the failure.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

KB_EV = 8.617333e-5      # Boltzmann constant, eV/K
T_REF_K = 298.15


# ─────────────────────────────────────────────────────────────────────────────
# 00  circle - the simplest manifold
# ─────────────────────────────────────────────────────────────────────────────

def circle(n_normal: int = 1000, n_anomaly: int = 200, noise: float = 0.03,
           seed: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Normal points lie on the unit circle. Anomalies sit INSIDE it,
    so every coordinate is within its normal range - only the shape differs."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n_normal)
    r = 1 + rng.normal(0, noise, n_normal)
    normal = pd.DataFrame({"x": r * np.cos(th), "y": r * np.sin(th)})
    th = rng.uniform(0, 2 * np.pi, n_anomaly)
    r = rng.uniform(0.2, 0.7, n_anomaly)
    anom = pd.DataFrame({"x": r * np.cos(th), "y": r * np.sin(th)})
    anom["anomaly_type"] = "inside_circle"
    return normal, anom


def arc(n: int = 1500, span_deg: float = 300.0, noise: float = 0.02,
        seed: int = 0) -> pd.DataFrame:
    """A 300-degree arc: its two ends are close in space, far along the curve."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, np.deg2rad(span_deg), n)
    return pd.DataFrame({"x": np.cos(th) + rng.normal(0, noise, n),
                         "y": np.sin(th) + rng.normal(0, noise, n),
                         "theta": th})


# ─────────────────────────────────────────────────────────────────────────────
# 01  Ohm + Joule - why physics priors matter
# ─────────────────────────────────────────────────────────────────────────────

OHM_FEATURES = ["current_a", "resistance_ohm", "voltage_v", "power_w", "temp_rise_c"]


def ohm_joule(n_normal: int = 2000, n_anomaly: int = 400, seed: int = 0
              ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Physics:  V = I R,   P = V I,   dT = 0.1 * P   (+ sensor noise)
    Anomaly 'spoofed_voltage': V copied from ANOTHER healthy row.
        Every column stays inside its normal range; only the LAW breaks.
    Anomaly 'hot_spot': temperature rise 40% higher than the power explains.
    """
    rng = np.random.default_rng(seed)

    def make(n):
        I = rng.uniform(1, 10, n)
        R = rng.uniform(0.5, 2.0, n)
        V = I * R + rng.normal(0, 0.05, n)
        P = V * I + rng.normal(0, 0.3, n)
        dT = 0.1 * P + rng.normal(0, 0.2, n)
        return pd.DataFrame(dict(zip(OHM_FEATURES, [I, R, V, P, dT])))

    normal = make(n_normal)
    a1 = make(n_anomaly // 2)
    a1["voltage_v"] = rng.permutation(make(n_anomaly // 2)["voltage_v"].values)
    a1["anomaly_type"] = "spoofed_voltage"
    a2 = make(n_anomaly - n_anomaly // 2)
    a2["temp_rise_c"] *= 1.4
    a2["anomaly_type"] = "hot_spot"
    return normal, pd.concat([a1, a2], ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 02  RF spectrum - 25 bands
# ─────────────────────────────────────────────────────────────────────────────

# name: (baseline dBm, natural sigma dB, group)
RF_BANDS: Dict[str, Tuple[float, float, str]] = {
    "GNSS_L1": (-128.0, 1.5, "gnss"), "GNSS_L2": (-131.0, 1.5, "gnss"),
    "GNSS_L5": (-127.5, 1.5, "gnss"), "GLONASS_G1": (-130.0, 1.5, "gnss"),
    "NAVIC_L5": (-129.0, 1.5, "gnss"),
    "ADSB_1090": (-85.0, 4.0, "air"), "VHF_AIR": (-90.0, 4.0, "air"),
    "LTE_700": (-72.0, 3.0, "cell"), "LTE_850": (-74.0, 3.0, "cell"),
    "LTE_900": (-73.0, 3.0, "cell"), "LTE_1800": (-76.0, 3.0, "cell"),
    "LTE_2100": (-78.0, 3.0, "cell"), "LTE_2300": (-80.0, 3.0, "cell"),
    "NR_3500": (-84.0, 3.0, "cell"),
    "WIFI_2G4": (-65.0, 4.0, "wifi"), "WIFI_5G": (-72.0, 4.0, "wifi"),
    "ISM_2G4_NB": (-95.0, 3.0, "drone"), "ISM_5G8": (-92.0, 3.0, "drone"),
    "ISM_433": (-96.0, 2.5, "ism"), "ISM_868": (-98.0, 2.5, "ism"),
    "FM_BCAST": (-45.0, 2.0, "bcast"), "UHF_TV": (-60.0, 2.5, "bcast"),
    "NOISE_FLOOR_LO": (-110.0, 1.0, "floor"), "NOISE_FLOOR_HI": (-104.0, 1.0, "floor"),
    "RX_TEMP_C": (35.0, 6.0, "rx"),
}
RF_FEATURES = list(RF_BANDS)
RF_ATTACKS = ["GNSS_JAM", "GNSS_SPOOF", "DRONE_LINK", "COORDINATED"]


def rf_spectrum(n_normal: int = 3000, n_per_attack: int = 150, seed: int = 0
                ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Normal spectrum = baseline + three hidden physical drivers + noise:
        traffic load (time of day)  -> raises cell + wifi together
        receiver temperature        -> raises every band's floor slightly (kTB)
        ionosphere / sky geometry   -> moves all GNSS bands together
    So the 25 bands live near a 3-D manifold - that is what MW learns.

    Attacks:
        GNSS_JAM     all GNSS bands +15..30 dB             (loud, easy)
        GNSS_SPOOF   only L1 +3..5 dB, L2/L5 unchanged      (breaks L1-L2 link)
        DRONE_LINK   2.4/5.8 GHz narrow-band +8..15 dB
        COORDINATED  wifi up AND cellular down by ~1.5 sigma each.
                     Every band is individually normal; the COMBINATION
                     contradicts the traffic driver. Only a manifold sees it.
    """
    rng = np.random.default_rng(seed)
    base = np.array([v[0] for v in RF_BANDS.values()])
    sig = np.array([v[1] for v in RF_BANDS.values()])
    grp = np.array([v[2] for v in RF_BANDS.values()])
    idx = {n: i for i, n in enumerate(RF_FEATURES)}

    def make(n):
        load = rng.normal(0, 1, (n, 1))          # traffic
        temp = rng.normal(0, 1, (n, 1))          # receiver temperature
        sky = rng.normal(0, 1, (n, 1))           # ionosphere
        X = np.tile(base, (n, 1)).astype(float)
        X += load * np.where(np.isin(grp, ["cell", "wifi"]), 0.9 * sig, 0.0)
        X += load * np.where(grp == "drone", 0.3 * sig, 0.0)
        X += temp * np.where(grp == "floor", 0.6, 0.15)
        X += sky * np.where(grp == "gnss", 1.2, 0.0)
        X[:, idx["RX_TEMP_C"]] = 35 + 6 * temp[:, 0]
        X += rng.normal(0, 1, X.shape) * np.where(grp == "rx", 0.5, 0.35 * sig)
        return X

    normal = pd.DataFrame(make(n_normal), columns=RF_FEATURES)
    parts = []
    gnss = [idx[n] for n in RF_FEATURES if RF_BANDS[n][2] == "gnss"]
    cell = [idx[n] for n in RF_FEATURES if RF_BANDS[n][2] == "cell"]
    wifi = [idx[n] for n in RF_FEATURES if RF_BANDS[n][2] == "wifi"]
    for atk in RF_ATTACKS:
        X = make(n_per_attack)
        if atk == "GNSS_JAM":
            X[:, gnss] += rng.uniform(15, 30, (n_per_attack, 1))
        elif atk == "GNSS_SPOOF":
            X[:, idx["GNSS_L1"]] += rng.uniform(3, 5, n_per_attack)
        elif atk == "DRONE_LINK":
            X[:, [idx["ISM_2G4_NB"], idx["ISM_5G8"]]] += rng.uniform(8, 15, (n_per_attack, 1))
        elif atk == "COORDINATED":
            X[:, wifi] += 1.5 * sig[wifi]
            X[:, cell] -= 1.5 * sig[cell]
        df = pd.DataFrame(X, columns=RF_FEATURES)
        df["anomaly_type"] = atk
        parts.append(df)
    return normal, pd.concat(parts, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 03  Battery fleet - Arrhenius + sqrt(t) calendar fade + cycle fade
# ─────────────────────────────────────────────────────────────────────────────

BATTERY_FEATURES = ["temperature_c", "c_rate", "dod", "soc_avg", "cycle_count",
                    "calendar_days", "internal_resistance_mohm", "soh"]
BATTERY_TRUTH = {"activation_energy_ev": 0.45, "cal_coeff": 1.5e-3, "cyc_coeff": 4.0e-5}


def arrhenius(temp_c, ea_ev):
    T = np.asarray(temp_c) + 273.15
    return np.exp(-ea_ev / KB_EV * (1.0 / T - 1.0 / T_REF_K))


def battery_fade(temp_c, c_rate, dod, soc_avg, cycles, days,
                 ea=BATTERY_TRUTH["activation_energy_ev"],
                 a=BATTERY_TRUTH["cal_coeff"], b=BATTERY_TRUTH["cyc_coeff"]):
    """Capacity fade = calendar (sqrt t) + cycling (linear), both Arrhenius-accelerated."""
    arr = arrhenius(temp_c, ea)
    cal = a * np.sqrt(days) * arr * (1 + 0.5 * (soc_avg - 0.5))
    cyc = b * cycles * arr * (1 + 0.6 * (c_rate - 0.5)) * (1 + 0.8 * (dod - 0.8))
    return cal + cyc


def battery_fleet(n_normal: int = 3000, n_per_anomaly: int = 150, seed: int = 0
                  ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    One row per LFP cell (fleet snapshot).  SOH = 1 - fade(...) + noise.
    IR (milli-ohm) = 1.0 * (1 + 2.5 * (1 - SOH)) + noise.

    Anomalies:
        accelerated_fade  SOH 4-8 points below what physics predicts (plating / defect)
        soh_spoof         old cell reports SOH 0.98-1.0 (tampered BMS telemetry)
        resistance_rise   IR +25-40% with no matching capacity loss (loose busbar)
    """
    rng = np.random.default_rng(seed)

    def make(n):
        days = rng.uniform(30, 1500, n)
        cycles = days * rng.uniform(0.3, 1.5, n)
        T = rng.uniform(15, 45, n)
        c = rng.uniform(0.2, 1.0, n)
        dod = rng.uniform(0.5, 0.95, n)
        soc = rng.uniform(0.4, 0.8, n)
        soh = 1 - battery_fade(T, c, dod, soc, cycles, days) + rng.normal(0, 0.004, n)
        ir = 1.0 * (1 + 2.5 * (1 - soh)) + rng.normal(0, 0.01, n)
        return pd.DataFrame(dict(zip(BATTERY_FEATURES, [T, c, dod, soc, cycles, days, ir, soh])))

    normal = make(n_normal)
    a = make(n_per_anomaly)
    a["soh"] -= rng.uniform(0.04, 0.08, n_per_anomaly)
    a["internal_resistance_mohm"] = 1.0 * (1 + 2.5 * (1 - a["soh"]))
    a["anomaly_type"] = "accelerated_fade"
    b = make(n_per_anomaly)
    b["calendar_days"] = rng.uniform(1000, 1500, n_per_anomaly)
    b["cycle_count"] = b["calendar_days"] * rng.uniform(1.0, 1.5, n_per_anomaly)
    b["soh"] = rng.uniform(0.98, 1.0, n_per_anomaly)
    b["anomaly_type"] = "soh_spoof"
    c = make(n_per_anomaly)
    c["internal_resistance_mohm"] *= rng.uniform(1.25, 1.4, n_per_anomaly)
    c["anomaly_type"] = "resistance_rise"
    return normal, pd.concat([a, b, c], ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 04  Battery pack - for manifold algebra
# ─────────────────────────────────────────────────────────────────────────────

PACK_ELECTRICAL = ["current_a", "soc", "r_int_mohm", "voltage_v"]
PACK_THERMAL = ["temp_ambient_c", "coolant_flow_lpm", "temp_cell_c"]
PACK_AGING = ["cycle_count", "soh"]
PACK_FEATURES = PACK_ELECTRICAL + PACK_THERMAL + PACK_AGING
JOULE_K = 1.0          # deg C per W at 1 L/min, scaled by flow^-0.8


def lfp_ocv(soc):
    """Simplified LFP open-circuit voltage curve."""
    soc = np.asarray(soc)
    return 3.20 + 0.12 * soc + 0.08 * np.tanh((soc - 0.08) * 12) - 0.06 * np.exp(-(1 - soc) * 25)


def joule_rise(current_a, r_int_mohm, flow_lpm):
    """Steady-state temperature rise from I^2 R heating, cooled by coolant."""
    return JOULE_K * current_a ** 2 * (r_int_mohm * 1e-3) / np.power(flow_lpm, 0.8)


def battery_pack(n_normal: int = 4000, n_per_anomaly: int = 150, seed: int = 0
                 ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Electrical:  V = OCV(SOC) - I * R
    Thermal:     T_cell = T_amb + k * I^2 R / flow^0.8     (depends on electrical!)
    Aging:       SOH = 1 - 3e-5 * cycles                   (independent here)

    Anomalies:
        cooling_failure  T_cell 4-8 C hotter than I^2R and flow explain
        voltage_drift    voltage sensor reads +40..70 mV
        aging_spoof      2000+ cycle cell reports SOH 0.99
    """
    rng = np.random.default_rng(seed)

    def make(n):
        I = rng.uniform(-150, 150, n)                 # + discharge, - charge
        soc = rng.uniform(0.15, 0.95, n)
        R = rng.uniform(0.8, 1.4, n)                  # milli-ohm
        V = lfp_ocv(soc) - I * R * 1e-3 + rng.normal(0, 0.003, n)
        Ta = rng.uniform(20, 40, n)
        flow = rng.uniform(2, 8, n)
        Tc = Ta + joule_rise(I, R, flow) + rng.normal(0, 0.3, n)
        cyc = rng.uniform(0, 3000, n)
        soh = 1 - 3e-5 * cyc + rng.normal(0, 0.004, n)
        return pd.DataFrame(dict(zip(PACK_FEATURES, [I, soc, R, V, Ta, flow, Tc, cyc, soh])))

    normal = make(n_normal)
    a = make(n_per_anomaly); a["temp_cell_c"] += rng.uniform(4, 8, n_per_anomaly)
    a["anomaly_type"] = "cooling_failure"
    b = make(n_per_anomaly); b["voltage_v"] += rng.uniform(0.04, 0.07, n_per_anomaly)
    b["anomaly_type"] = "voltage_drift"
    c = make(n_per_anomaly); c["cycle_count"] = rng.uniform(2000, 3000, n_per_anomaly)
    c["soh"] = rng.uniform(0.985, 0.995, n_per_anomaly)
    c["anomaly_type"] = "aging_spoof"
    return normal, pd.concat([a, b, c], ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 05  Battery trajectories - for the Lorentzian arrow of time
# ─────────────────────────────────────────────────────────────────────────────

def battery_trajectories(n_cells: int = 60, months: int = 36, seed: int = 0
                         ) -> List[pd.DataFrame]:
    """Monthly (t, soh, ir) per cell, fading smoothly by the fleet physics."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_cells):
        T, c, dod, soc = rng.uniform(15, 45), rng.uniform(0.2, 1.0), \
            rng.uniform(0.5, 0.95), rng.uniform(0.4, 0.8)
        per_day = rng.uniform(0.3, 1.5)
        days = np.arange(1, months + 1) * 30.0
        soh = 1 - battery_fade(T, c, dod, soc, days * per_day, days) + rng.normal(0, 0.0015, months)
        ir = 1.0 * (1 + 2.5 * (1 - soh)) + rng.normal(0, 0.004, months)
        out.append(pd.DataFrame({"cell": k, "t_days": days, "soh": soh,
                                 "internal_resistance_mohm": ir,
                                 "temperature_c": T}))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 06  Taylor-Green vortex - an exact Navier-Stokes solution
# ─────────────────────────────────────────────────────────────────────────────

NS_FEATURES = ["x", "y", "t", "u", "v", "p", "omega", "du_dx", "du_dy", "dv_dx", "dv_dy"]


def taylor_green(n_normal: int = 4000, n_per_anomaly: int = 200, nu: float = 0.05,
                 seed: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    2-D Taylor-Green vortex (exact incompressible NS solution):
        F = exp(-2 nu t)
        u =  sin x cos y F        v = -cos x sin y F
        p = -(cos 2x + cos 2y) F^2 / 4
        omega = dv/dx - du/dy = 2 sin x sin y F
        du/dx + dv/dy = 0          (incompressible)

    Anomalies:
        compressible     du/dx shifted: divergence != 0   (sensor or solver bug)
        vorticity_glitch omega inconsistent with velocity gradients
        no_decay         t=5 sample carrying the t=0 field (energy did not decay)
    """
    rng = np.random.default_rng(seed)

    def make(n, t=None):
        x, y = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
        t = rng.uniform(0, 5, n) if t is None else np.full(n, float(t))
        F = np.exp(-2 * nu * t)
        u, v = np.sin(x) * np.cos(y) * F, -np.cos(x) * np.sin(y) * F
        p = -(np.cos(2 * x) + np.cos(2 * y)) * F ** 2 / 4
        du_dx, du_dy = np.cos(x) * np.cos(y) * F, -np.sin(x) * np.sin(y) * F
        dv_dx, dv_dy = np.sin(x) * np.sin(y) * F, -np.cos(x) * np.cos(y) * F
        om = dv_dx - du_dy
        X = np.stack([x, y, t, u, v, p, om, du_dx, du_dy, dv_dx, dv_dy], 1)
        X[:, 3:] += rng.normal(0, 0.01, (n, 8))
        return pd.DataFrame(X, columns=NS_FEATURES)

    normal = make(n_normal)
    a = make(n_per_anomaly); a["du_dx"] += rng.choice([-1, 1], n_per_anomaly) * rng.uniform(0.25, 0.4, n_per_anomaly)
    a["anomaly_type"] = "compressible"
    b = make(n_per_anomaly); b["omega"] += rng.choice([-1, 1], n_per_anomaly) * rng.uniform(0.3, 0.5, n_per_anomaly)
    b["anomaly_type"] = "vorticity_glitch"
    c = make(n_per_anomaly, t=0.0); c["t"] = 5.0
    c["anomaly_type"] = "no_decay"
    return normal, pd.concat([a, b, c], ignore_index=True)
