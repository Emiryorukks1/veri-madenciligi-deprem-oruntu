"""v3 özellikleri için birim testleri: model kalıcılığı, risk tahmini ve canlı akış ayrıştırıcısı."""
import ast
from pathlib import Path

import pandas as pd

from src import config as C
from src import live_feed as LF
from src import modeling as M


def test_model_bundle_save_load_and_monotonic_risk(tmp_path):
    """Herhangi bir scikit-learn sürümünde kaydet-yükle-tahmin döngüsünü doğrular."""
    df = pd.read_csv(C.PROCESSED_CATALOG)
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=True)
    ds = M.build_aftershock_dataset(df, min_mag=4.3)
    out = M.train_and_evaluate(ds)

    model_path = tmp_path / "aftershock_risk_model.joblib"
    M.save_model_bundle(out, model_path)
    bundle = M.load_model_bundle(model_path)
    assert bundle["test_roc_auc"] > 0.70

    low_scenario = dict(main_mag=4.4, depth=25.0, n_after_24h=0, max_after_24h=0.0, energy_24h_log=0.0)
    high_scenario = dict(main_mag=7.2, depth=10.0, n_after_24h=15, max_after_24h=6.0, energy_24h_log=14.5)

    p_low = M.predict_aftershock_risk(bundle, low_scenario)
    p_high = M.predict_aftershock_risk(bundle, high_scenario)

    assert 0.0 <= p_low["probability"] <= 1.0
    assert 0.0 <= p_high["probability"] <= 1.0
    assert p_high["probability"] > p_low["probability"]
    assert len(p_high["contributions"]) == len(bundle["features"])


def test_live_feed_parser_handles_valid_and_empty_csv():
    assert LF.parse_live_csv("").empty
    sample = (
        "time,latitude,longitude,depth,mag,type,place\n"
        "2026-12-01T10:15:00.000Z,38.42,27.14,10.5,4.2,earthquake,Izmir\n"
        "2026-12-01T10:30:00.000Z,38.50,27.20,bad,4.1,earthquake,\n"
        "2026-12-01T10:45:00.000Z,38.60,27.30,8.0,3.8,earthquake,\n"
        "2026-12-01T11:00:00.000Z,39.00,35.00,5.0,2.8,quarry blast,Quarry\n"
    )
    df = LF.parse_live_csv(sample)
    assert len(df) == 2
    assert df.iloc[-1]["nearest_city"] == "İzmir"
    assert df.iloc[0]["place"] == "Bilinmiyor"
    assert (df["energy_J"] > 0).all()


def test_streamlit_app_has_no_module_shadowing_or_timestamp_add_vline():
    app_path = Path(C.ROOT) / "app" / "streamlit_app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            assert node.target.id != "M", "Döngü değişkeni `M` modülünü ezmemelidir."
    assert 'add_vline(x=r["time"]' not in source
