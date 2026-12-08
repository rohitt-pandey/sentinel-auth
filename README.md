# SentinelAuth — Real-Time Authentication & Anomaly Detection Microservice

**SentinelAuth** is a production-grade, containerized async Python microservice that validates cryptographically signed authentication requests (ES256/RS256), enforces distributed sliding-window rate limits in Redis, extracts real-time behavioral features, scores risk in **< 20 ms** using **ONNX Runtime**, and persists anonymized audit logs to PostgreSQL with **zero raw PII stored**.

---

## System Architecture

![SentinelAuth Architecture Diagram](docs/architecture.svg)

> Editable Excalidraw source: [docs/architecture.excalidraw](docs/architecture.excalidraw) (open in [excalidraw.com](https://excalidraw.com) or the VS Code Excalidraw extension).

```mermaid
flowchart LR
    Client["Auth Client / Gateway\n(Signed JWT or Detached ES256/RS256)"]
    API["FastAPI + Uvicorn\n(RequestID + Structlog JSON)"]
    Sec["Security Layer\n(ES256/RS256 Verify + HMAC-SHA256 PII Hash)"]
    RL["Redis Rate Limiter\n(Atomic Lua ZSET Sliding Window)"]
    FE["Feature Extractor\n(1m/5m Velocity, Failure Ratio,\nHaversine Geo-Jump, Device Hash)"]
    ML["ONNX Risk Engine\n(IsolationForest < 20ms CPU\n+ Rule Fallback)"]
    PG[("PostgreSQL\n(Async SQLAlchemy 2.0\nAnonymized Audit Logs)")]
    Metrics["In-Memory Metrics\n(p50 / p95 / p99 + Decision Counts)"]

    Client -->|"POST /api/v1/auth/verify"| API
    API --> Sec
    Sec -->|"user_hash / ip_hash"| RL
    RL -->|"Allowed"| FE
    RL -->|"429 BLOCK"| API
    FE -->|"8-dim float32 vector"| ML
    ML -->|"ALLOW / CHALLENGE / BLOCK"| API
    API -->|"BackgroundTasks (non-blocking)"| PG
    API --> Metrics
```

---

## Quickstart

### 1. Generate Signing Keys & HMAC Secret
```bash
python scripts/gen_keys.py
cp .env.example .env
# Paste the generated HMAC_SECRET_KEY into .env
```

### 2. Train & Export the ONNX Model
```bash
python -m ml.generate_data
python -m ml.train
python -m ml.export_onnx
```

### 3. Run with Docker Compose
```bash
docker compose up --build
```
The API will be available at `http://localhost:8000` (interactive OpenAPI docs at `http://localhost:8000/docs`).

### 4. Run Locally (Development)
```bash
python -m venv .venv
.venv\Scripts\activate        # or: source .venv/bin/activate
pip install -e ".[ml,dev]"
uvicorn app.main:app --reload --port 8000
```

---

## API Reference & `curl` Examples

### `POST /api/v1/auth/verify`
Validates the cryptographic signature, checks the Redis sliding-window rate limit, extracts real-time behavioral features, and returns a risk decision:
- **`ALLOW`**: `risk_score < 0.45`
- **`CHALLENGE`**: `0.45 <= risk_score <= 0.75`
- **`BLOCK`**: `risk_score > 0.75` (or HTTP `429` when rate-limited)

```bash
curl -X POST http://localhost:8000/api/v1/auth/verify \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: req-demo-001" \
  -d '{
    "user_id": "alice@example.com",
    "device_fingerprint": "macbook-pro-14-m3",
    "ip_address": "203.0.113.42",
    "geo": { "lat": 37.7749, "lon": -122.4194 },
    "timestamp": "2026-12-06T16:30:00Z",
    "auth_success": true,
    "signature": "<ES256_JWT_OR_BASE64_SIGNATURE>"
  }'
```

**Example Response (`200 OK`):**
```json
{
  "decision": "ALLOW",
  "risk_score": 0.1423,
  "reasons": ["normal_behavior"],
  "latency_ms": 4.812
}
```

### `GET /api/v1/metrics`
```bash
curl http://localhost:8000/api/v1/metrics
```
```json
{
  "total_requests": 1250,
  "decisions": {
    "ALLOW": 1002,
    "CHALLENGE": 68,
    "BLOCK": 180
  },
  "rate_limit_hits": 42,
  "anomaly_rate_percent": 19.84,
  "latency_ms": {
    "p50": 3.41,
    "p95": 8.92,
    "p99": 14.37
  }
}
```

### `GET /health`
```bash
curl http://localhost:8000/health
```
Returns `200 OK` when PostgreSQL, Redis, and the ONNX Runtime session are healthy, or `503 Service Unavailable` if any dependency is degraded.

---

## ML Model Evaluation (`IsolationForest` -> ONNX)

Trained on 20,000 synthetic authentication events (10% credential stuffing & impossible-travel anomalies, 25% stratified holdout = 5,000 test samples / 500 anomalies) using `StandardScaler` + `IsolationForest` (`n_estimators=120`, `max_samples=256`):

| Metric | Normal Class | Anomaly Class |
| :--- | :---: | :---: |
| **Precision** | 1.00 | 0.99 |
| **Recall** | 1.00 | 0.99 |
| **F1-Score** | 1.00 | 0.99 |
| **ROC-AUC** | **1.0000** | **1.0000** |

- **ONNX Artifact:** `ml/artifacts/isolation_forest.onnx` (944.6 KB)
- **Sklearn ↔ ONNX Parity:** Max score difference `2.24e-08`

---

## Load Test Benchmark Template (`Locust`)

Run the mixed traffic simulation (80% normal logins, 20% credential stuffing / geo-jump attacks):
```bash
locust -f loadtest/locustfile.py --host http://localhost:8000 --users 100 --spawn-rate 20 --run-time 1m --headless
```

| Concurrency (Users) | Target RPS | p50 Latency (ms) | p95 Latency (ms) | p99 Latency (ms) | Error Rate (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 100 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 250 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Testing & Linting

```bash
pytest -v
ruff check app ml scripts tests loadtest
```

---

## Architecture Trade-Offs & Scaling Notes

1. **Redis Lua Sliding Window vs. Fixed Window:**
   - Using an atomic Lua script over a Redis Sorted Set (`ZREMRANGEBYSCORE` + `ZCARD` + `ZADD` + `PEXPIRE`) eliminates boundary burstiness present in fixed-window counters and prevents race conditions across horizontally scaled API replicas.
2. **Non-Blocking Async Audit Writes:**
   - PostgreSQL `INSERT`s run in FastAPI `BackgroundTasks` after the risk decision is computed, keeping database I/O off the critical `< 20 ms` response path. At very high throughput (>10k RPS), this can be swapped for a bounded `asyncio.Queue` batch-inserter or Kafka/Redpanda producer without changing the API contract.
3. **Fail-Open vs. Fail-Closed ML Inference:**
   - `RiskEngine` enforces a strict `ML_INFERENCE_TIMEOUT_MS` budget (default `18.0 ms`) via `asyncio.wait_for`. If ONNX Runtime times out or errors and `FAIL_OPEN_ON_ML_ERROR=true`, it falls back to a deterministic rule-based scorer (`geo_jump_speed_kmh`, `req_count_1m`, `failure_ratio_5m`, `device_mismatch`) rather than dropping legitimate logins. Setting `FAIL_OPEN_ON_ML_ERROR=false` switches to fail-closed (`risk_score=0.99` -> `BLOCK`) for high-security endpoints.
4. **Zero Raw PII Guarantee:**
   - `user_id`, `ip_address`, and `device_fingerprint` are hashed immediately upon request validation with a keyed `HMAC-SHA256` secret. Neither Redis keys, structured JSON logs, nor PostgreSQL audit rows ever contain raw PII.
