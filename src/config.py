"""Configuration module for ML Recommendation System."""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Optional, List
from enum import Enum


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class ModelBackend(str, Enum):
    PYTORCH = "pytorch"
    ONNX = "onnx"
    TRITON = "triton"


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # Application
    app_name: str = Field(default="ML Recommendation System", description="Application name")
    environment: Environment = Field(default=Environment.DEVELOPMENT)
    debug: bool = Field(default=False)
    
    # API Settings
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(default=4)
    api_reload: bool = Field(default=False)
    
    # Model Settings
    model_name: str = Field(default="recommendation_classifier")
    model_version: str = Field(default="1.0.0")
    model_backend: ModelBackend = Field(default=ModelBackend.PYTORCH)
    model_path: str = Field(default="data/models")
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")
    mlflow_experiment_name: str = Field(default="recommendation-experiments")
    
    # Data Pipeline
    batch_size: int = Field(default=1024)
    num_workers: int = Field(default=4)
    data_raw_path: str = Field(default="data/raw")
    data_processed_path: str = Field(default="data/processed")
    
    # Kafka Streaming
    kafka_bootstrap_servers: str = Field(default="localhost:9092")
    kafka_input_topic: str = Field(default="user-events")
    kafka_output_topic: str = Field(default="recommendations")
    kafka_consumer_group: str = Field(default="recommendation-consumer")
    
    # Database
    database_url: str = Field(default="postgresql://user:pass@localhost:5432/recommendations")
    redis_url: str = Field(default="redis://localhost:6379/0")
    
    # Drift Detection
    drift_detection_enabled: bool = Field(default=True)
    drift_threshold: float = Field(default=0.1)
    drift_reference_path: str = Field(default="data/reference")
    drift_check_interval: int = Field(default=3600)  # seconds
    
    # Monitoring
    prometheus_enabled: bool = Field(default=True)
    prometheus_port: int = Field(default=9090)
    log_level: str = Field(default="INFO")
    
    # Inference Optimization
    inference_batch_size: int = Field(default=32)
    inference_timeout: int = Field(default=30)  # seconds
    cache_enabled: bool = Field(default=True)
    cache_ttl: int = Field(default=300)  # seconds
    
    # Security
    api_key: Optional[str] = Field(default=None)
    allowed_hosts: List[str] = Field(default=["*"])
    
    # Feature Flags
    enable_batch_pipeline: bool = Field(default=True)
    enable_streaming_pipeline: bool = Field(default=True)
    enable_drift_detection: bool = Field(default=True)
    enable_model_retraining: bool = Field(default=True)


class PipelineSettings(BaseSettings):
    """Settings specific to data pipelines."""
    
    model_config = SettingsConfigDict(
        env_prefix="PIPELINE_",
        extra="ignore",
    )
    
    # Batch Pipeline
    batch_schedule: str = Field(default="0 * * * *")  # Cron expression
    batch_source: str = Field(default="s3://bucket/data")
    batch_format: str = Field(default="parquet")
    
    # Streaming Pipeline
    streaming_checkpoint_dir: str = Field(default="checkpoints")
    streaming_window_size: int = Field(default=60)  # seconds
    streaming_watermark: int = Field(default=30)  # seconds
    
    # Preprocessing
    categorical_features: List[str] = Field(default=["user_id", "item_category", "device_type"])
    numerical_features: List[str] = Field(default=["age", "session_duration", "click_count"])
    target_column: str = Field(default="conversion")
    
    # Feature Engineering
    embedding_dim: int = Field(default=128)
    max_sequence_length: int = Field(default=100)
    min_word_frequency: int = Field(default=5)


settings = Settings()
pipeline_settings = PipelineSettings()
