# SENTINEL REST API Reference

Interactive OpenAPI documentation is served automatically by FastAPI at `/docs` and `/redoc`.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Returns API, database, and model availability status (`healthy` or `degraded`). |
| `GET` | `/api/v1/models` | Returns loaded model metadata, evaluation metrics, feature schema, and dataset summary. |
| `POST` | `/api/v1/predict` | Predicts a single network flow record with strict schema validation and optional SHAP explanation. |
| `POST` | `/api/v1/predict/batch` | Accepts `.csv` file upload (<= 25 MB), runs vectorized inference, persists records, and returns summary + download URL. |
| `GET` | `/api/v1/predict/batch/{job_id}` | Polls status and summary of a batch analysis job. |
| `GET` | `/api/v1/predict/batch/{job_id}/download` | Downloads batch prediction results as a `.csv` file. |
| `GET` | `/api/v1/analytics/overview` | Returns total analyzed flows, benign/malicious counts, detection rate, distribution, and recent detections. |
| `GET` | `/api/v1/analytics/trends` | Returns time-series flow counts when timestamp data is available. |
| `GET` | `/api/v1/analytics/distribution` | Returns category breakdown with optional `category`, `start_date`, `end_date` filters. |
| `GET` | `/api/v1/predictions` | Returns paginated, searchable, filterable prediction history. |
| `GET` | `/api/v1/predictions/{prediction_id}` | Returns full prediction record, sanitized input features, and stored explanation. |
| `POST` | `/api/v1/predictions/{prediction_id}/explain` | Computes or retrieves cached local SHAP attributions for a stored prediction. |
| `GET` | `/api/v1/explanations/global` | Returns cached global SHAP feature importance and summary figure URL. |
| `GET` | `/api/v1/reports/figures/{filename}` | Serves generated PNG evaluation/SHAP figures with filename validation. |

## Example Single Prediction Request

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "binary",
    "include_explanation": true,
    "features": {
      "destination_port": 80,
      "flow_duration": 98000,
      "total_fwd_packets": 42,
      "total_backward_packets": 2,
      "total_length_of_fwd_packets": 22000,
      "total_length_of_bwd_packets": 180,
      "fwd_packet_length_max": 1460,
      "fwd_packet_length_mean": 523.8,
      "bwd_packet_length_max": 90,
      "bwd_packet_length_mean": 90,
      "flow_bytes_s": 226326.5,
      "flow_packets_s": 448.9,
      "flow_iat_mean": 2279.0,
      "flow_iat_std": 950.0,
      "fwd_iat_total": 75000,
      "bwd_iat_total": 12000,
      "syn_flag_count": 2,
      "rst_flag_count": 1,
      "psh_flag_count": 10,
      "ack_flag_count": 18,
      "init_win_bytes_forward": 29200,
      "packet_length_variance": 185000
    }
  }'
```
