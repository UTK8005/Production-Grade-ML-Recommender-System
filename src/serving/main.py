"""FastAPI serving module for model inference."""
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
import time
import json

from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd

from src.config import settings
from src.models.classifier import PyTorchClassifier, ModelEvaluator

logger = logging.getLogger(__name__)


# Request/Response Models
class RecommendationRequest(BaseModel):
    """Request model for recommendations."""
    
    user_id: str = Field(..., description="User identifier")
    item_id: str = Field(..., description="Item identifier")
    features: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Additional features for prediction"
    )
    context: Optional[Dict[str, Any]] = Field(
        default=None, 
        description="Context information (device, time, etc.)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "user_id": "user_123",
                "item_id": "item_456",
                "features": {
                    "age": 25,
                    "session_duration": 120,
                    "click_count": 5
                },
                "context": {
                    "device": "mobile",
                    "hour": 14
                }
            }
        }


class RecommendationResponse(BaseModel):
    """Response model for recommendations."""
    
    user_id: str
    item_id: str
    prediction: int = Field(..., description="Predicted class (0 or 1)")
    confidence: float = Field(..., description="Prediction confidence score")
    probabilities: List[float] = Field(..., description="Class probabilities")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
    model_version: str = Field(..., description="Model version used")
    request_id: str = Field(..., description="Unique request identifier")
    timestamp: str = Field(..., description="Response timestamp")


class BatchRecommendationRequest(BaseModel):
    """Batch request model."""
    
    requests: List[RecommendationRequest] = Field(
        ..., 
        min_items=1, 
        max_items=1000
    )


class BatchRecommendationResponse(BaseModel):
    """Batch response model."""
    
    responses: List[RecommendationResponse]
    total_latency_ms: float
    average_latency_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str
    model_loaded: bool
    model_version: str
    timestamp: str
    uptime_seconds: float


class MetricsResponse(BaseModel):
    """Metrics endpoint response."""
    
    total_requests: int
    successful_predictions: int
    failed_predictions: int
    average_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float


# Inference Engine
class InferenceEngine:
    """Model inference engine with caching and batching."""
    
    def __init__(self):
        self.model: Optional[PyTorchClassifier] = None
        self._model_version = "unknown"
        self._is_loaded = False
        self._request_count = 0
        self._latencies = []
        self._start_time = time.time()
        
        # Cache
        self._cache = {}
        self._cache_enabled = settings.cache_enabled
        self._cache_ttl = settings.cache_ttl
    
    def load_model(self, model_path: str) -> None:
        """Load model from disk."""
        logger.info(f"Loading model from {model_path}")
        
        try:
            self.model = PyTorchClassifier(input_dim=1)  # Will be overwritten
            self.model.load(model_path)
            self._model_version = datetime.now().strftime("%Y%m%d")
            self._is_loaded = True
            
            logger.info(f"Model loaded successfully. Version: {self._model_version}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self._is_loaded = False
            raise
    
    def predict(
        self,
        features: np.ndarray,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """Make prediction."""
        if not self._is_loaded:
            raise RuntimeError("Model not loaded")
        
        start_time = time.time()
        
        # Check cache
        cache_key = None
        if use_cache and self._cache_enabled:
            cache_key = hash(features.tobytes())
            if cache_key in self._cache:
                cached_result, cached_time = self._cache[cache_key]
                if time.time() - cached_time < self._cache_ttl:
                    return cached_result
        
        # Make prediction
        proba = self.model.predict_proba(features)
        prediction = int(np.argmax(proba[0]))
        confidence = float(np.max(proba[0]))
        
        latency_ms = (time.time() - start_time) * 1000
        
        result = {
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': proba[0].tolist(),
            'latency_ms': latency_ms
        }
        
        # Update cache
        if cache_key and self._cache_enabled:
            self._cache[cache_key] = (result, time.time())
        
        # Track metrics
        self._request_count += 1
        self._latencies.append(latency_ms)
        if len(self._latencies) > 10000:
            self._latencies = self._latencies[-10000:]
        
        return result
    
    def predict_batch(
        self,
        features_batch: List[np.ndarray]
    ) -> List[Dict[str, Any]]:
        """Make batch predictions."""
        results = []
        
        for features in features_batch:
            result = self.predict(features, use_cache=False)
            results.append(result)
        
        return results
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get inference metrics."""
        latencies = np.array(self._latencies) if self._latencies else np.array([0])
        
        return {
            'total_requests': self._request_count,
            'average_latency_ms': float(np.mean(latencies)),
            'p95_latency_ms': float(np.percentile(latencies, 95)),
            'p99_latency_ms': float(np.percentile(latencies, 99)),
            'uptime_seconds': time.time() - self._start_time
        }
    
    def clear_cache(self) -> None:
        """Clear inference cache."""
        self._cache.clear()
        logger.info("Cache cleared")


# Global inference engine
inference_engine = InferenceEngine()


# FastAPI Application
def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    
    app = FastAPI(
        title=settings.app_name,
        description="Production-grade ML Recommendation API",
        version=settings.model_version,
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    # Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_hosts,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Request logging middleware
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start_time = time.time()
        
        response = await call_next(request)
        
        duration = time.time() - start_time
        logger.info(
            f"{request.method} {request.url.path} - "
            f"Status: {response.status_code} - "
            f"Duration: {duration:.3f}s"
        )
        
        return response
    
    # Exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "type": type(exc).__name__}
        )
    
    return app


app = create_app()


# Endpoints
@app.on_event("startup")
async def startup_event():
    """Initialize application on startup."""
    logger.info("Starting up recommendation service...")
    
    # Load model
    try:
        model_path = f"{settings.model_path}/model.pt"
        inference_engine.load_model(model_path)
    except Exception as e:
        logger.warning(f"Could not load model on startup: {e}")
    
    logger.info("Startup complete")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down recommendation service...")


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint."""
    return {
        "message": "ML Recommendation Service",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if inference_engine._is_loaded else "degraded",
        model_loaded=inference_engine._is_loaded,
        model_version=inference_engine._model_version,
        timestamp=datetime.now().isoformat(),
        uptime_seconds=time.time() - inference_engine._start_time
    )


@app.post("/predict", response_model=RecommendationResponse)
async def predict(request: RecommendationRequest) -> RecommendationResponse:
    """Make a single recommendation prediction."""
    if not inference_engine._is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Prepare features
        feature_vector = prepare_features(request)
        
        # Make prediction
        result = inference_engine.predict(feature_vector)
        
        return RecommendationResponse(
            user_id=request.user_id,
            item_id=request.item_id,
            prediction=result['prediction'],
            confidence=result['confidence'],
            probabilities=result['probabilities'],
            latency_ms=result['latency_ms'],
            model_version=inference_engine._model_version,
            request_id=f"req_{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchRecommendationResponse)
async def predict_batch(request: BatchRecommendationRequest) -> BatchRecommendationResponse:
    """Make batch recommendation predictions."""
    if not inference_engine._is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    
    try:
        responses = []
        
        for req in request.requests:
            feature_vector = prepare_features(req)
            result = inference_engine.predict(feature_vector)
            
            responses.append(RecommendationResponse(
                user_id=req.user_id,
                item_id=req.item_id,
                prediction=result['prediction'],
                confidence=result['confidence'],
                probabilities=result['probabilities'],
                latency_ms=result['latency_ms'],
                model_version=inference_engine._model_version,
                request_id=f"req_{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
                timestamp=datetime.now().isoformat()
            ))
        
        total_latency = (time.time() - start_time) * 1000
        
        return BatchRecommendationResponse(
            responses=responses,
            total_latency_ms=total_latency,
            average_latency_ms=total_latency / len(responses)
        )
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get service metrics."""
    metrics = inference_engine.get_metrics()
    
    return MetricsResponse(
        total_requests=metrics['total_requests'],
        successful_requests=metrics.get('successful_requests', metrics['total_requests']),
        failed_requests=metrics.get('failed_requests', 0),
        average_latency_ms=metrics['average_latency_ms'],
        p95_latency_ms=metrics['p95_latency_ms'],
        p99_latency_ms=metrics['p99_latency_ms']
    )


@app.post("/cache/clear")
async def clear_cache():
    """Clear inference cache."""
    inference_engine.clear_cache()
    return {"status": "ok", "message": "Cache cleared"}


@app.get("/model/info")
async def model_info():
    """Get model information."""
    return {
        "model_version": inference_engine._model_version,
        "model_loaded": inference_engine._is_loaded,
        "cache_enabled": inference_engine._cache_enabled,
        "cache_ttl_seconds": inference_engine._cache_ttl
    }


# Helper functions
def prepare_features(request: RecommendationRequest) -> np.ndarray:
    """Prepare feature vector from request."""
    # Combine all features
    features = {**request.features}
    
    if request.context:
        features.update(request.context)
    
    # Convert to array (in production, use proper feature preprocessing)
    feature_values = list(features.values())
    
    # Handle non-numeric values
    numeric_values = []
    for v in feature_values:
        if isinstance(v, (int, float)):
            numeric_values.append(v)
        elif isinstance(v, str):
            numeric_values.append(hash(v) % 10000)
        else:
            numeric_values.append(0)
    
    # Pad or truncate to expected size
    expected_size = 100  # Should match model input dim
    if len(numeric_values) < expected_size:
        numeric_values.extend([0] * (expected_size - len(numeric_values)))
    else:
        numeric_values = numeric_values[:expected_size]
    
    return np.array([numeric_values], dtype=np.float32)


def main():
    """Run the FastAPI server."""
    import uvicorn
    
    uvicorn.run(
        "src.serving.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        workers=settings.api_workers if not settings.api_reload else 1
    )


if __name__ == "__main__":
    main()
