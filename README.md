# ML Recommendation System

A production-grade machine learning recommendation system with batch/streaming data pipelines, classification algorithms, model experimentation, drift detection, and optimized serving.

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ML Recommendation System                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │   Batch      │    │  Streaming   │    │    Real-time │                  │
│  │   Pipeline   │    │   Pipeline   │    │    Inference │                  │
│  │              │    │              │    │              │                  │
│  │  - Parquet   │    │  - Kafka     │    │  - FastAPI   │                  │
│  │  - CSV       │    │  - Spark     │    │  - ONNX      │                  │
│  │  - JSON      │    │  - Flink     │    │  - Triton    │                  │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘                  │
│         │                   │                   │                          │
│         └───────────────────┼───────────────────┘                          │
│                             ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    Data Processing Layer                            │   │
│  │  - ETL Pipeline  - Feature Engineering  - Data Validation          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                             │                                              │
│                             ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      Model Layer                                    │   │
│  │  - PyTorch Classifier  - Ensemble Models  - Model Registry         │   │
│  │  - MLflow Tracking  - Hyperparameter Tuning                        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                             │                                              │
│                             ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    Monitoring Layer                                 │   │
│  │  - Data Drift Detection  - Prediction Drift  - Quality Monitoring  │   │
│  │  - Prometheus  - Grafana  - Alerts                                 │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## ✨ Features

### 1. Data Ingestion Pipelines
- **Batch Processing**: Support for Parquet, CSV, JSON formats
- **Streaming**: Kafka-based real-time data ingestion
- **ETL Pipeline**: Validation, cleaning, feature extraction
- **Data Quality**: Automated validation and quality checks

### 2. Classification Algorithm
- **PyTorch Neural Network**: Configurable deep learning model
- **Ensemble Models**: Combine multiple classifiers
- **Sklearn Interface**: Familiar fit/predict API
- **Early Stopping**: Automatic training optimization

### 3. Model Experimentation
- **MLflow Integration**: Full experiment tracking
- **Hyperparameter Tuning**: Grid search with tracking
- **Model Registry**: Version control for models
- **Experiment Comparison**: Compare runs and metrics

### 4. Drift Detection
- **Data Drift**: Statistical tests and Evidently AI integration
- **Prediction Drift**: Monitor confidence and class distribution
- **PSI Calculation**: Population Stability Index
- **Quality Monitoring**: Automated data quality reports

### 5. Inference Optimization
- **ONNX Runtime**: Optimized CPU/GPU inference
- **Model Quantization**: INT8 quantization for speed
- **Triton Support**: NVIDIA Triton Inference Server
- **Caching**: Redis-backed prediction caching

### 6. API Serving
- **FastAPI**: High-performance async API
- **Batch Predictions**: Efficient batch processing
- **Health Checks**: Comprehensive health endpoints
- **Metrics**: Prometheus-compatible metrics

### 7. Testing
- **Unit Tests**: Comprehensive component testing
- **Integration Tests**: Pipeline integration testing
- **E2E Tests**: Full system validation
- **70%+ Coverage**: Minimum coverage threshold

### 8. CI/CD Pipeline
- **GitHub Actions**: Automated testing and deployment
- **Docker**: Multi-stage builds
- **Kubernetes**: Production deployment configs
- **Automated Alerts**: Slack/PagerDuty integration

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose
- PostgreSQL 15+
- Redis 7+
- Kafka (optional, for streaming)

### Installation

```bash
# Clone repository
git clone https://github.com/your-org/ml-recommendation-system.git
cd ml-recommendation-system

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
```

### Running with Docker Compose

```bash
# Start all services
cd deployments/docker
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f api
```

### Local Development

```bash
# Run API server
uvicorn src.serving.main:app --reload --host 0.0.0.0 --port 8000

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## 📁 Project Structure

```
ml-recommendation-system/
├── src/
│   ├── config.py              # Configuration management
│   ├── ingestion/             # Data ingestion pipelines
│   │   ├── data_sources.py    # Batch & streaming sources
│   │   └── etl_pipeline.py    # ETL processing
│   ├── preprocessing/         # Feature engineering
│   │   └── feature_engineering.py
│   ├── models/                # ML models
│   │   ├── classifier.py      # Classification algorithms
│   │   └── train.py           # Training pipeline
│   ├── experiments/           # Experiment tracking
│   │   └── tracking.py        # MLflow integration
│   ├── monitoring/            # Drift & quality monitoring
│   │   └── drift.py           # Drift detection
│   └── serving/               # API serving
│       ├── main.py            # FastAPI application
│       └── optimization.py    # ONNX/Triton optimization
├── tests/
│   ├── unit/                  # Unit tests
│   ├── integration/           # Integration tests
│   └── e2e/                   # End-to-end tests
├── deployments/
│   ├── docker/                # Docker configurations
│   └── kubernetes/            # K8s configurations
├── .github/workflows/         # CI/CD pipelines
├── configs/                   # Configuration files
└── data/                      # Data directories
```

## 📖 API Documentation

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint |
| `/health` | GET | Health check |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |
| `/metrics` | GET | Prometheus metrics |
| `/model/info` | GET | Model information |
| `/cache/clear` | POST | Clear inference cache |
| `/docs` | GET | Swagger documentation |

### Example Request

```bash
# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_123",
    "item_id": "item_456",
    "features": {"age": 25, "session_duration": 120},
    "context": {"device": "mobile", "hour": 14}
  }'

# Batch prediction
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "requests": [
      {"user_id": "u1", "item_id": "i1", "features": {}},
      {"user_id": "u2", "item_id": "i2", "features": {}}
    ]
  }'
```

## 🔧 Configuration

### Environment Variables

```bash
# Application
APP_ENV=production
DEBUG=false
LOG_LEVEL=INFO

# API
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# Model
MODEL_NAME=recommendation_classifier
MODEL_PATH=/app/data/models
MLFLOW_TRACKING_URI=http://localhost:5000

# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/recommendations
REDIS_URL=redis://localhost:6379/0

# Kafka (streaming)
KAFKA_BOOTSTRAP_SERVERS=localhost:9092
KAFKA_INPUT_TOPIC=user-events
KAFKA_OUTPUT_TOPIC=recommendations

# Drift Detection
DRIFT_DETECTION_ENABLED=true
DRIFT_THRESHOLD=0.1
```

## 📊 Monitoring

### Metrics Exposed

- `prediction_requests_total`: Total prediction requests
- `prediction_latency_seconds`: Prediction latency histogram
- `model_version_info`: Current model version
- `drift_detected`: Drift detection status
- `data_quality_score`: Data quality metric

### Grafana Dashboards

Access Grafana at `http://localhost:3000` (admin/admin)

Pre-configured dashboards:
- System Overview
- Model Performance
- Drift Detection
- Data Quality

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test types
pytest tests/unit/ -v
pytest tests/integration/ -v -m integration
pytest tests/e2e/ -v -m e2e

# Run with coverage
pytest tests/ --cov=src --cov-report=html --cov-fail-under=70

# Run slow tests
pytest tests/ -m slow
```

## 🚢 Deployment

### Docker

```bash
# Build image
docker build -f deployments/docker/Dockerfile -t ml-recommendation:latest .

# Run container
docker run -p 8000:8000 ml-recommendation:latest
```

### Kubernetes

```bash
# Deploy to Kubernetes
kubectl apply -f deployments/kubernetes/

# Check status
kubectl get pods -l app=ml-recommendation
```

## 🔐 Security

- API key authentication (optional)
- Rate limiting via NGINX
- Input validation
- PII masking in logs
- Security scanning with Bandit

## 📈 Performance Benchmarks

| Metric | Value |
|--------|-------|
| Single prediction latency (p50) | < 10ms |
| Single prediction latency (p99) | < 50ms |
| Batch prediction (100 items) | < 500ms |
| Throughput | 1000+ req/s |
| Model size | ~50MB |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- ML Team - Initial work

## 🙏 Acknowledgments

- MLflow for experiment tracking
- Evidently AI for drift detection
- FastAPI for the web framework
- PyTorch for deep learning
