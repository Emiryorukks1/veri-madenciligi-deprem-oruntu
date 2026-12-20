"""Veri ön işleme ve özellik mühendisliği."""
from __future__ import annotations

from functools import lru_cache
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from . import config as C

LAT0, LON0 = 38.5, 35.0  # projeksiyon merkezi


def project_km(lat, lon):
    """Eş-dikdörtgen projeksiyon ile (enlem, boylam) → (x_km, y_km).

    Çalışma alanı küçük olduğundan (≈ 9° x 20°) hata, kümeleme için ihmal edilebilir düzeydedir.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    x = C.EARTH_RADIUS_KM * np.radians(lon - LON0) * np.cos(np.radians(LAT0))
    y = C.EARTH_RADIUS_KM * np.radians(lat - LAT0)
    return x, y


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * C.EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def nearest_city(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    names = np.array(list(C.REFERENCE_CITIES.keys()))
    pts = np.radians(np.array(list(C.REFERENCE_CITIES.values())))
    tree = BallTree(pts, metric="haversine")
    dist, idx = tree.query(np.radians(np.c_[lat, lon]), k=1)
    return names[idx[:, 0]], dist[:, 0] * C.EARTH_RADIUS_KM


def _fault_points(step_km: float = 1.0) -> np.ndarray | None:
    """Fay çizgilerini ~1 km aralıklı noktalara böler (en yakın fay mesafesi için)."""
    if not C.FAULTS_FILE.exists():
        return None
    gj = json.loads(C.FAULTS_FILE.read_text(encoding="utf-8"))
    pts = []
    for feat in gj["features"]:
        for line in feat["geometry"]["coordinates"]:
            line = np.asarray(line)[:, :2]
            for (lon1, lat1), (lon2, lat2) in zip(line[:-1], line[1:]):
                d = haversine_km(lat1, lon1, lat2, lon2)
                n = max(int(np.ceil(d / step_km)), 1)
                t = np.linspace(0, 1, n, endpoint=False)
                pts.append(np.c_[lat1 + t * (lat2 - lat1), lon1 + t * (lon2 - lon1)])
            pts.append(line[-1:, ::-1])
    return np.vstack(pts) if pts else None


@lru_cache(maxsize=1)
def _fault_tree() -> BallTree | None:
    fp = _fault_points()
    if fp is None:
        return None
    return BallTree(np.radians(fp), metric="haversine")


def distance_to_fault(lat, lon) -> np.ndarray:
    tree = _fault_tree()
    if tree is None:
        return np.full(len(lat), np.nan)
    dist, _ = tree.query(np.radians(np.c_[lat, lon]), k=1)
    return dist[:, 0] * C.EARTH_RADIUS_KM


def load_raw() -> pd.DataFrame:
    return pd.read_csv(C.RAW_CATALOG)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Temizlik: yalnızca depremler, geçerli değerler, tekrarsız kayıtlar."""
    n0 = len(df)
    df = df[df["type"] == "earthquake"].copy()
    df = df.dropna(subset=["time", "latitude", "longitude", "mag", "depth"])
    df = df.drop_duplicates("id")
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    df = df.sort_values("time").reset_index(drop=True)
    df["depth"] = df["depth"].clip(lower=0)
    print(f"Temizlik: {n0} → {len(df)} olay")
    return df[["id", "time", "latitude", "longitude", "depth", "mag", "magType", "place",
               "net", "horizontalError", "depthError", "magError"]]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time_local"] = df["time"].dt.tz_convert("Europe/Istanbul")
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    df["hour_local"] = df["time_local"].dt.hour
    t0 = pd.Timestamp(f"{C.START_YEAR}-01-01", tz="UTC")
    df["t_days"] = (df["time"] - t0).dt.total_seconds() / 86400.0
    df["x_km"], df["y_km"] = project_km(df["latitude"], df["longitude"])
    df["depth_class"] = pd.cut(df["depth"], [-1, 15, 35, 70, 1000],
                               labels=["Çok sığ (0-15)", "Sığ (15-35)", "Orta (35-70)", "Derin (>70)"])
    df["mag_class"] = pd.cut(df["mag"], [0, 3, 4, 5, 6, 10],
                             labels=["<3", "3-4", "4-5", "5-6", "6+"], right=False)
    df["nearest_city"], df["city_dist_km"] = nearest_city(df["latitude"], df["longitude"])
    df["fault_dist_km"] = distance_to_fault(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    # Sismik moment (N·m) ve açığa çıkan enerji (J) - Hanks & Kanamori (1979)
    df["moment_Nm"] = 10 ** (1.5 * df["mag"] + 9.1)
    df["energy_J"] = 10 ** (1.5 * df["mag"] + 4.8)
    return df


def build() -> pd.DataFrame:
    return add_features(clean(load_raw()))
