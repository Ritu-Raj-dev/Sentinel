"""API and database integration tests for SENTINEL FastAPI backend."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient


def _build_valid_feature_payload(client: TestClient) -> dict[str, float]:
    models_resp = client.get("/api/v1/models")
    assert models_resp.status_code == 200
    schema = models_resp.json()["models"]["binary"]["feature_schema"]
    return {item["name"]: float(item["default_value"]) for item in schema}


def test_health_and_models_endpoints(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["database_healthy"] is True
    assert data["model_available"] is True
    assert "binary" in data["available_modes"]

    models_resp = api_client.get("/api/v1/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    assert "binary" in models_data["models"]
    assert "multiclass" in models_data["models"]


def test_single_prediction_validation_and_persistence(api_client: TestClient) -> None:
    valid_features = _build_valid_feature_payload(api_client)

    # 1. Valid single prediction with explanation
    resp = api_client.post(
        "/api/v1/predict",
        json={"features": valid_features, "mode": "binary", "include_explanation": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_label"] in {"BENIGN", "ATTACK"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["explanation"] is not None
    pred_id = body["id"]

    # 2. Verify persisted record retrieval and on-demand explanation
    detail_resp = api_client.get(f"/api/v1/predictions/{pred_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["id"] == pred_id

    exp_resp = api_client.post(f"/api/v1/predictions/{pred_id}/explain")
    assert exp_resp.status_code == 200
    assert len(exp_resp.json()["contributions"]) > 0

    # 3. Missing required feature -> 422
    incomplete = dict(valid_features)
    first_key = next(iter(incomplete))
    incomplete.pop(first_key)
    missing_resp = api_client.post(
        "/api/v1/predict", json={"features": incomplete, "mode": "binary"}
    )
    assert missing_resp.status_code == 422

    # 4. Unexpected feature -> 422
    unexpected = dict(valid_features)
    unexpected["rogue_unknown_feature"] = 99.0
    unexp_resp = api_client.post("/api/v1/predict", json={"features": unexpected, "mode": "binary"})
    assert unexp_resp.status_code == 422


def test_batch_csv_upload_download_and_invalid_files(
    api_client: TestClient,
    trained_workspace: dict[str, Path],
) -> None:
    csv_path = trained_workspace["data_dir"] / "sample" / "fixture_flows.csv"
    with csv_path.open("rb") as f:
        resp = api_client.post(
            "/api/v1/predict/batch",
            files={"file": ("fixture_flows.csv", f, "text/csv")},
            data={"mode": "binary"},
        )
    assert resp.status_code == 200
    batch_data = resp.json()
    assert batch_data["status"] == "completed"
    assert batch_data["total_records"] == 160
    assert batch_data["benign_count"] + batch_data["malicious_count"] == 160

    # Download generated CSV
    dl_resp = api_client.get(batch_data["download_url"])
    assert dl_resp.status_code == 200
    assert "predicted_label" in dl_resp.text

    # Invalid file extension
    bad_ext = api_client.post(
        "/api/v1/predict/batch",
        files={"file": ("payload.txt", b"not,a,csv", "text/plain")},
        data={"mode": "binary"},
    )
    assert bad_ext.status_code == 400

    # Missing required feature columns in CSV
    bad_cols_csv = pd.DataFrame({"wrong_col": [1, 2, 3]}).to_csv(index=False).encode("utf-8")
    bad_cols = api_client.post(
        "/api/v1/predict/batch",
        files={"file": ("bad_cols.csv", io.BytesIO(bad_cols_csv), "text/csv")},
        data={"mode": "binary"},
    )
    assert bad_cols.status_code == 400


def test_analytics_pagination_and_global_explanations(api_client: TestClient) -> None:
    valid_features = _build_valid_feature_payload(api_client)
    for _ in range(3):
        api_client.post("/api/v1/predict", json={"features": valid_features, "mode": "binary"})

    ov = api_client.get("/api/v1/analytics/overview")
    assert ov.status_code == 200
    assert ov.json()["total_analyzed"] >= 3

    trends = api_client.get("/api/v1/analytics/trends")
    assert trends.status_code == 200
    assert "available" in trends.json()

    dist = api_client.get("/api/v1/analytics/distribution")
    assert dist.status_code == 200
    assert dist.json()["total_records"] >= 3

    paginated = api_client.get("/api/v1/predictions?page=1&page_size=2")
    assert paginated.status_code == 200
    assert len(paginated.json()["items"]) == 2

    global_exp = api_client.get("/api/v1/explanations/global?mode=binary")
    assert global_exp.status_code == 200
    assert len(global_exp.json()["top_features"]) > 0


def test_model_unavailable_behavior(empty_model_client: TestClient) -> None:
    health = empty_model_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["model_available"] is False

    pred = empty_model_client.post(
        "/api/v1/predict",
        json={"features": {"destination_port": 80}, "mode": "binary"},
    )
    assert pred.status_code == 503

    exp = empty_model_client.get("/api/v1/explanations/global?mode=binary")
    assert exp.status_code == 503
