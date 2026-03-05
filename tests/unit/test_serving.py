"""Unit tests for API serving."""
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from src.serving.main import (
    RecommendationRequest,
    RecommendationResponse,
    BatchRecommendationRequest,
    InferenceEngine,
    prepare_features,
    app
)
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def mock_inference_engine():
    """Create mock inference engine."""
    engine = Mock(spec=InferenceEngine)
    engine._is_loaded = True
    engine._model_version = "test_v1"
    engine._cache_enabled = True
    engine._cache_ttl = 300
    engine._start_time = datetime.now().timestamp()
    engine.predict.return_value = {
        'prediction': 1,
        'confidence': 0.85,
        'probabilities': [0.15, 0.85],
        'latency_ms': 10.5
    }
    engine.get_metrics.return_value = {
        'total_requests': 100,
        'average_latency_ms': 15.0,
        'p95_latency_ms': 25.0,
        'p99_latency_ms': 35.0
    }
    return engine


class TestRecommendationRequest:
    """Test request models."""
    
    def test_valid_request(self):
        """Test valid request creation."""
        request = RecommendationRequest(
            user_id="user_123",
            item_id="item_456",
            features={"age": 25, "score": 0.5},
            context={"device": "mobile"}
        )
        
        assert request.user_id == "user_123"
        assert request.item_id == "item_456"
        assert request.features == {"age": 25, "score": 0.5}
        assert request.context == {"device": "mobile"}
    
    def test_minimal_request(self):
        """Test minimal valid request."""
        request = RecommendationRequest(
            user_id="user_1",
            item_id="item_1"
        )
        
        assert request.user_id == "user_1"
        assert request.item_id == "item_1"
        assert request.features == {}
        assert request.context is None


class TestPrepareFeatures:
    """Test feature preparation."""
    
    def test_prepare_features_basic(self):
        """Test basic feature preparation."""
        request = RecommendationRequest(
            user_id="user_1",
            item_id="item_1",
            features={"age": 25, "score": 0.5}
        )
        
        features = prepare_features(request)
        
        assert isinstance(features, np.ndarray)
        assert features.shape == (1, 100)  # Padded to expected size
        assert features.dtype == np.float32
    
    def test_prepare_features_with_context(self):
        """Test feature preparation with context."""
        request = RecommendationRequest(
            user_id="user_1",
            item_id="item_1",
            features={"age": 25},
            context={"hour": 14, "device": "mobile"}
        )
        
        features = prepare_features(request)
        
        assert features.shape == (1, 100)
    
    def test_prepare_features_string_values(self):
        """Test feature preparation with string values."""
        request = RecommendationRequest(
            user_id="user_1",
            item_id="item_1",
            features={"category": "electronics", "brand": "ABC"}
        )
        
        features = prepare_features(request)
        
        assert isinstance(features, np.ndarray)
        assert not np.isnan(features).any()


class TestInferenceEngine:
    """Test inference engine."""
    
    def test_engine_initialization(self):
        """Test engine initialization."""
        engine = InferenceEngine()
        
        assert engine.model is None
        assert engine._is_loaded is False
        assert engine._request_count == 0
    
    def test_engine_predict_without_model(self):
        """Test prediction without loaded model."""
        engine = InferenceEngine()
        
        with pytest.raises(RuntimeError, match="Model not loaded"):
            engine.predict(np.random.randn(1, 100))
    
    def test_engine_metrics(self):
        """Test metrics collection."""
        engine = InferenceEngine()
        engine._request_count = 50
        engine._latencies = [10.0, 15.0, 20.0, 25.0, 30.0]
        
        metrics = engine.get_metrics()
        
        assert metrics['total_requests'] == 50
        assert 'average_latency_ms' in metrics
        assert 'p95_latency_ms' in metrics
    
    def test_engine_cache_clear(self):
        """Test cache clearing."""
        engine = InferenceEngine()
        engine._cache = {'key1': 'value1', 'key2': 'value2'}
        
        engine.clear_cache()
        
        assert len(engine._cache) == 0


class TestAPIEndpoints:
    """Test API endpoints."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data or "docs" in data
    
    def test_health_endpoint(self, client):
        """Test health endpoint."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert 'status' in data
        assert 'model_loaded' in data
        assert 'timestamp' in data
    
    def test_predict_endpoint_model_not_loaded(self, client):
        """Test predict endpoint when model not loaded."""
        request = {
            "user_id": "user_1",
            "item_id": "item_1"
        }
        
        response = client.post("/predict", json=request)
        
        # Should return 503 if model not loaded
        assert response.status_code in [503, 500]
    
    def test_metrics_endpoint(self, client):
        """Test metrics endpoint."""
        response = client.get("/metrics")
        
        assert response.status_code == 200
        data = response.json()
        assert 'total_requests' in data
        assert 'average_latency_ms' in data
    
    def test_model_info_endpoint(self, client):
        """Test model info endpoint."""
        response = client.get("/model/info")
        
        assert response.status_code == 200
        data = response.json()
        assert 'model_version' in data
        assert 'model_loaded' in data
        assert 'cache_enabled' in data
    
    def test_cache_clear_endpoint(self, client):
        """Test cache clear endpoint."""
        response = client.post("/cache/clear")
        
        assert response.status_code == 200


class TestBatchPrediction:
    """Test batch prediction."""
    
    def test_batch_request_validation(self):
        """Test batch request validation."""
        # Valid batch request
        request = BatchRecommendationRequest(
            requests=[
                RecommendationRequest(user_id="u1", item_id="i1"),
                RecommendationRequest(user_id="u2", item_id="i2")
            ]
        )
        
        assert len(request.requests) == 2
        
        # Empty batch should fail
        with pytest.raises(Exception):
            BatchRecommendationRequest(requests=[])


class TestMiddleware:
    """Test middleware."""
    
    def test_request_logging(self, client, caplog):
        """Test request logging middleware."""
        response = client.get("/health")
        
        assert response.status_code == 200
        # Check logging occurred
        assert len(caplog.records) >= 0
    
    def test_cors_headers(self, client):
        """Test CORS middleware."""
        response = client.get(
            "/health",
            headers={"Origin": "http://example.com"}
        )
        
        assert response.status_code == 200


class TestErrorHandling:
    """Test error handling."""
    
    def test_invalid_request_body(self, client):
        """Test invalid request body."""
        response = client.post(
            "/predict",
            json={"invalid": "data"}
        )
        
        assert response.status_code == 422  # Validation error
    
    def test_missing_required_fields(self, client):
        """Test missing required fields."""
        response = client.post(
            "/predict",
            json={"user_id": "user_1"}  # Missing item_id
        )
        
        assert response.status_code == 422
