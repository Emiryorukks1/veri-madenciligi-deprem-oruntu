"""USGS FDSN API üzerinden Türkiye ve çevresi için canlı (son N gün) deprem akışı."""
from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from . import config as C
from .preprocessing import distance_to_fault, nearest_city


def parse_live_csv(csv_text: str) -> pd.DataFrame:
    """USGS CSV yanıtını temizler ve en yakın şehir + aktif fay uzaklığını ekler."""
    if not csv_text or not csv_text.strip():
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(csv_text))
    if df.empty:
        return df
    if "type" in df.columns:
        df = df[df["type"] == "earthquake"].copy()
    for col in ("latitude", "longitude", "mag", "depth"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["time", "latitude", "longitude", "mag", "depth"])
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=True)
    df["depth"] = df["depth"].clip(lower=0)
    if "place" not in df.columns:
        df["place"] = "Bilinmiyor"
    else:
        df["place"] = df["place"].fillna("Bilinmiyor")
    df["nearest_city"], df["city_dist_km"] = nearest_city(df["latitude"], df["longitude"])
    df["fault_dist_km"] = distance_to_fault(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    df["energy_J"] = 10 ** (1.5 * df["mag"] + 4.8)
    return df.sort_values("time", ascending=False).reset_index(drop=True)


def fetch_recent_earthquakes(days: int = 30, min_mag: float = 2.5, timeout: int = 30) -> pd.DataFrame:
    """Son `days` gün içinde Türkiye bölgesindeki depremleri USGS'den anlık çeker."""
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days)
    params = dict(
        format="csv",
        starttime=start.strftime("%Y-%m-%dT%H:%M:%S"),
        endtime=now.strftime("%Y-%m-%dT%H:%M:%S"),
        minlatitude=C.BBOX["min_lat"],
        maxlatitude=C.BBOX["max_lat"],
        minlongitude=C.BBOX["min_lon"],
        maxlongitude=C.BBOX["max_lon"],
        minmagnitude=min_mag,
        orderby="time",
    )
    headers = {"User-Agent": "TurkiyeDepremOruntuMadenciligi/1.0"}
    r = requests.get(C.USGS_URL, params=params, headers=headers, timeout=timeout)
    if r.status_code == 204 or not r.text.strip():
        return pd.DataFrame()
    r.raise_for_status()
    return parse_live_csv(r.text)
