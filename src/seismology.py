"""Sismolojik analizler.

- Tamamlanma büyüklüğü (Mc) - Maksimum Eğrilik yöntemi
- Gutenberg-Richter b-değeri - Aki-Utsu en çok olabilirlik kestirimi
- Gardner-Knopoff (1974) artçı ayıklama (declustering)
- Omori-Utsu yasası - en çok olabilirlik ile parametre kestirimi ve artçı tahmini
- Båth yasası
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .preprocessing import haversine_km

# --------------------------------------------------------------------------
# Gutenberg-Richter
# --------------------------------------------------------------------------

def magnitude_of_completeness(mags, bin_width: float = 0.1, correction: float = 0.2) -> float:
    """Maksimum Eğrilik (MAXC) + düzeltme (Woessner & Wiemer, 2005)."""
    mags = np.asarray(mags)
    bins = np.arange(np.floor(mags.min() * 10) / 10, mags.max() + bin_width, bin_width)
    counts, edges = np.histogram(mags, bins=bins)
    return float(np.round(edges[np.argmax(counts)] + correction, 1))


@dataclass
class GRResult:
    mc: float
    b: float
    b_err: float
    a: float
    n: int

    def __str__(self) -> str:
        return f"Mc={self.mc:.1f}  b={self.b:.2f}±{self.b_err:.2f}  a={self.a:.2f}  (N={self.n})"


def gutenberg_richter(mags, mc: float | None = None, bin_width: float = 0.1) -> GRResult:
    """log10 N(≥M) = a - b·M  →  Aki (1965) & Utsu MLE, Shi & Bolt (1982) hata."""
    mags = np.asarray(mags)
    if mc is None:
        mc = magnitude_of_completeness(mags, bin_width)
    m = mags[mags >= mc - 1e-9]
    n = len(m)
    if n < 2:
        raise ValueError(f"Gutenberg-Richter hesabı için Mc={mc} üzerinde en az 2 olay gerekir (N={n}).")
    mean = m.mean()
    denom = max(float(mean - (mc - bin_width / 2)), 1e-6)
    b = np.log10(np.e) / denom
    b_err = 2.3 * b ** 2 * np.sqrt(np.sum((m - mean) ** 2) / (n * (n - 1)))
    a = np.log10(n) + b * mc
    return GRResult(mc=mc, b=float(b), b_err=float(b_err), a=float(a), n=n)


def rolling_b_value(df: pd.DataFrame, mc: float, window: int = 250, step: int = 25) -> pd.DataFrame:
    """Zaman içinde kayan pencere ile b-değeri (gerilme değişimlerinin dolaylı göstergesi)."""
    d = df[df["mag"] >= mc].sort_values("time")
    rows = []
    for i in range(0, len(d) - window, step):
        w = d.iloc[i:i + window]
        r = gutenberg_richter(w["mag"].to_numpy(), mc=mc)
        rows.append(dict(time=w["time"].iloc[-1], b=r.b, b_err=r.b_err))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Gardner-Knopoff artçı ayıklama
# --------------------------------------------------------------------------

def gk_window(mag):
    """Gardner & Knopoff (1974) uzay (km) ve zaman (gün) pencereleri."""
    mag = np.asarray(mag, dtype=float)
    dist = 10 ** (0.1238 * mag + 0.983)
    time = np.where(mag >= 6.5, 10 ** (0.032 * mag + 2.7389), 10 ** (0.5409 * mag - 0.547))
    return dist, time


def decluster_gardner_knopoff(df: pd.DataFrame) -> pd.DataFrame:
    """Her olaya `cluster_id` ve `is_mainshock` atar.

    Büyükten küçüğe sırayla her ana şok için GK penceresine düşen daha küçük
    olaylar (öncü ve artçılar) aynı kümeye atanır. Zaman sıralı diziler üzerinde
    `searchsorted` ile pencere dışı olaylar hiç taranmaz → O(n log n) civarı.
    """
    df = df.sort_values("time").reset_index(drop=True)
    t = df["t_days"].to_numpy()
    lat = df["latitude"].to_numpy()
    lon = df["longitude"].to_numpy()
    mag = df["mag"].to_numpy()
    n = len(df)
    win_d, win_t = gk_window(mag)

    cluster = np.full(n, -1, dtype=int)
    is_main = np.zeros(n, dtype=bool)
    order = np.argsort(-mag, kind="stable")
    cid = 0
    for i in order:
        if cluster[i] != -1:
            continue
        lo = np.searchsorted(t, t[i] - win_t[i], side="left")
        hi = np.searchsorted(t, t[i] + win_t[i], side="right")
        idx = np.arange(lo, hi)
        idx = idx[(cluster[idx] == -1) & (mag[idx] <= mag[i])]
        d = haversine_km(lat[i], lon[i], lat[idx], lon[idx])
        members = idx[d <= win_d[i]]
        cluster[members] = cid
        cluster[i] = cid
        is_main[i] = True
        cid += 1

    df["gk_cluster"] = cluster
    df["is_mainshock"] = is_main
    sizes = df.groupby("gk_cluster")["id"].transform("size")
    df["gk_cluster_size"] = sizes
    df["event_role"] = np.where(is_main, np.where(sizes > 1, "Ana şok", "Bağımsız"), "Artçı/Öncü")
    main_time = df.loc[is_main].set_index("gk_cluster")["t_days"]
    df.loc[~is_main & (df["t_days"] < df["gk_cluster"].map(main_time)), "event_role"] = "Öncü"
    df.loc[df["event_role"] == "Artçı/Öncü", "event_role"] = "Artçı"
    return df


# --------------------------------------------------------------------------
# Omori-Utsu yasası
# --------------------------------------------------------------------------

@dataclass
class OmoriResult:
    K: float
    c: float
    p: float
    t_start: float
    t_end: float
    n: int

    def rate(self, t):
        return self.K / (np.asarray(t) + self.c) ** self.p

    def expected_count(self, t1, t2):
        """[t1, t2] gün aralığında beklenen artçı sayısı."""
        if abs(self.p - 1) < 1e-6:
            return self.K * (np.log(t2 + self.c) - np.log(t1 + self.c))
        return self.K * ((t2 + self.c) ** (1 - self.p) - (t1 + self.c) ** (1 - self.p)) / (1 - self.p)

    def __str__(self) -> str:
        return f"K={self.K:.1f}  c={self.c:.3f} gün  p={self.p:.2f}  (N={self.n})"


def fit_omori(t_after_days, t_start: float = 0.0, t_end: float | None = None) -> OmoriResult:
    """Ogata (1983) en çok olabilirlik: log L = Σ log λ(t_i) - ∫ λ(t) dt."""
    t = np.asarray(t_after_days, dtype=float)
    t_end = float(t.max()) if t_end is None else t_end
    t = t[(t >= t_start) & (t <= t_end)]
    n = len(t)
    if n == 0:
        raise ValueError("Omori-Utsu uyumu için eğitim penceresinde en az 1 artçı gerekir.")

    def integral(K, c, p):
        if abs(p - 1) < 1e-6:
            return K * (np.log(t_end + c) - np.log(t_start + c))
        return K * ((t_end + c) ** (1 - p) - (t_start + c) ** (1 - p)) / (1 - p)

    def nll(theta):
        logc, p = theta
        c = np.exp(logc)
        # K için kapalı çözüm: ∂logL/∂K = 0 → K = n / ∫(t+c)^-p
        K = n / integral(1.0, c, p)
        return -(n * np.log(K) - p * np.sum(np.log(t + c)) - integral(K, c, p))

    best = None
    bounds = [(np.log(0.005), np.log(1.0)), (0.7, 1.5)]
    for logc0 in (np.log(0.02), np.log(0.1), np.log(0.5)):
        for p0 in (0.9, 1.1, 1.3):
            r = minimize(nll, x0=[logc0, p0], method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
    c = float(np.exp(best.x[0]))
    p = float(best.x[1])
    K = float(n / integral(1.0, c, p))
    return OmoriResult(K=K, c=c, p=p, t_start=t_start, t_end=t_end, n=n)


def aftershock_sequence(df: pd.DataFrame, main_id: str, radius_km: float | None = None,
                        days: float = 365, min_mag: float | None = None) -> pd.DataFrame:
    """Bir ana şokun etrafındaki artçıları (uzay-zaman penceresi) döndürür."""
    m = df.loc[df["id"] == main_id].iloc[0]
    if radius_km is None:
        radius_km = float(gk_window(m["mag"])[0])
    sel = df[(df["t_days"] > m["t_days"]) & (df["t_days"] <= m["t_days"] + days)].copy()
    sel["dist_km"] = haversine_km(m["latitude"], m["longitude"], sel["latitude"], sel["longitude"])
    sel = sel[sel["dist_km"] <= radius_km]
    if min_mag is not None:
        sel = sel[sel["mag"] >= min_mag]
    sel["t_after"] = sel["t_days"] - m["t_days"]
    return sel


def bath_difference(df: pd.DataFrame) -> pd.DataFrame:
    """Her GK kümesi için ana şok - en büyük artçı büyüklük farkı (Båth yasası: ≈1.2)."""
    rows = []
    for cid, g in df[df["gk_cluster_size"] >= 5].groupby("gk_cluster"):
        main = g[g["is_mainshock"]].iloc[0]
        after = g[(g["t_days"] > main["t_days"])]
        if len(after):
            rows.append(dict(gk_cluster=cid, main_mag=main["mag"], max_after=after["mag"].max(),
                             delta=main["mag"] - after["mag"].max(), n=len(g)))
    return pd.DataFrame(rows)
