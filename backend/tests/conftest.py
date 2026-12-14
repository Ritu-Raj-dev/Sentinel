"""Shared Pytest fixtures for ML, database, and FastAPI integration tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.ml.train import run_training_pipeline


def _create_fixture_csv(csv_path: Path, n_per_class: int = 40, seed: int = 123) -> Path:
    """Create a small deterministic CIC-IDS2017-like CSV fixture for unit & integration tests."""
    rng = np.random.default_rng(seed)
    rows = []
    classes = [
        ("BENIGN", 443, 12000, 8, 8, 900, 2200, 1, 0),
        ("DoS Hulk", 80, 95000, 40, 2, 18000, 140, 2, 1),
        ("PortScan", 21200, 350, 1, 1, 48, 40, 1, 1),
        ("DDoS", 80, 5000, 70, 1, 5600, 60, 6, 0),
    ]
    for idx_cls, (label, dport, dur, fpkt, bpkt, flen, blen, syn, rst) in enumerate(classes):
        for i in range(n_per_class):
            jitter = float(rng.uniform(0.85, 1.15))
            rows.append(
                {
                    "Timestamp": f"2026-12-01T10:{(i % 50):02d}:00+00:00",
                    " Destination Port ": float(dport + (i if label == "PortScan" else 0)),
                    "Flow Duration": round(dur * jitter, 2),
                    "Total Fwd Packets": float(fpkt + (i % 3)),
                    "Total Backward Packets": float(bpkt),
                    "Total Length of Fwd Packets": round(flen * jitter, 2),
                    "Total Length of Bwd Packets": round(blen * jitter, 2),
                    "Fwd Packet Length Max": round((flen / max(fpkt, 1)) * 1.4, 2),
                    "Fwd Packet Length Mean": round(flen / max(fpkt, 1), 2),
                    "Bwd Packet Length Max": round((blen / max(bpkt, 1)) * 1.3, 2),
                    "Bwd Packet Length Mean": round(blen / max(bpkt, 1), 2),
                    "Flow Bytes/s": round((flen + blen) / max(dur / 1e6, 1e-4), 2),
                    "Flow Packets/s": round((fpkt + bpkt) / max(dur / 1e6, 1e-4), 2),
                    "Flow IAT Mean": round(dur / max(fpkt + bpkt, 1), 2),
                    "Flow IAT Std": round((dur / max(fpkt + bpkt, 1)) * 0.4, 2),
                    "Fwd IAT Total": round(dur * 0.7, 2),
                    "Bwd IAT Total": round(dur * 0.4, 2),
                    "SYN Flag Count": float(syn),
                    "RST Flag Count": float(rst),
                    "PSH Flag Count": float(1 + idx_cls),
                    "ACK Flag Count": float(3 + idx_cls),
                    "Init Win Bytes Forward": float(8192 if idx_cls == 0 else 1024),
                    "Packet Length Variance": round(250.0 * jitter, 2),
                    " Label ": label,
                }
            )
    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture(scope="session")
def trained_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Train deterministic binary and multiclass models in an isolated temporary workspace."""
    root = tmp_path_factory.mktemp("sentinel_test_ws")
    data_dir = root / "data"
    model_dir = root / "models"
    reports_dir = root / "reports"
    _create_fixture_csv(data_dir / "sample" / "fixture_flows.csv")

    run_training_pipeline(
        data_dir=data_dir,
        model_dir=model_dir,
        reports_dir=reports_dir,
        modes=("binary", "multiclass"),
        random_state=42,
    )
    return {
        "root": root,
        "data_dir": data_dir,
        "model_dir": model_dir,
        "reports_dir": reports_dir,
    }


@pytest.fixture()
def api_client(
    trained_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    """Provide a FastAPI TestClient wired to a fresh SQLite DB and trained test models."""
    db_file = tmp_path / "test_sentinel.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("MODEL_DIR", str(trained_workspace["model_dir"]))
    monkeypatch.setenv("REPORTS_DIR", str(trained_workspace["reports_dir"]))
    monkeypatch.setenv("DATA_DIR", str(trained_workspace["data_dir"]))

    get_settings.cache_clear()
    app = create_app()
    with TestClient(app) as client:
        yield client
    get_settings.cache_clear()


@pytest.fixture()
def empty_model_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    """Provide a FastAPI TestClient with an empty model directory (model unavailable state)."""
    db_file = tmp_path / "empty_model.db"
    empty_models = tmp_path / "no_models"
    empty_models.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("MODEL_DIR", str(empty_models))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))

    get_settings.cache_clear()
    app = create_app()
    with TestClient(app) as client:
        yield client
    get_settings.cache_clear()
