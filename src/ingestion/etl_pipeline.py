"""ETL Pipeline for batch and streaming data processing."""
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime
from pathlib import Path
import hashlib

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import settings, pipeline_settings
from src.ingestion.data_sources import (
    BatchDataSource, StreamingDataSource,
    BatchDataSink, StreamingDataSink
)

logger = logging.getLogger(__name__)


class FeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract and transform features from raw data."""
    
    def __init__(
        self,
        categorical_features: Optional[List[str]] = None,
        numerical_features: Optional[List[str]] = None,
        embedding_dim: int = 128
    ):
        self.categorical_features = categorical_features or pipeline_settings.categorical_features
        self.numerical_features = numerical_features or pipeline_settings.numerical_features
        self.embedding_dim = embedding_dim
        self._category_mappings = {}
        self._numerical_stats = {}
    
    def fit(self, X: pd.DataFrame, y = None) -> 'FeatureExtractor':
        """Fit feature extractor on training data."""
        logger.info("Fitting feature extractor...")
        
        # Fit categorical encoders
        for col in self.categorical_features:
            if col in X.columns:
                unique_values = X[col].astype(str).unique()
                self._category_mappings[col] = {v: i for i, v in enumerate(unique_values)}
        
        # Fit numerical scalers
        for col in self.numerical_features:
            if col in X.columns:
                self._numerical_stats[col] = {
                    'mean': X[col].mean(),
                    'std': X[col].std(),
                    'min': X[col].min(),
                    'max': X[col].max()
                }
        
        logger.info(f"Fitted {len(self._category_mappings)} categorical and "
                   f"{len(self._numerical_stats)} numerical features")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted parameters."""
        logger.info("Transforming features...")
        result = X.copy()
        
        # Transform categorical features
        for col in self.categorical_features:
            if col in result.columns:
                mapping = self._category_mappings.get(col, {})
                result[f"{col}_encoded"] = result[col].astype(str).map(
                    lambda x: mapping.get(x, -1)
                )
        
        # Transform numerical features (standardization)
        for col in self.numerical_features:
            if col in result.columns:
                stats = self._numerical_stats.get(col, {})
                if stats:
                    mean, std = stats['mean'], stats['std']
                    if std > 0:
                        result[f"{col}_scaled"] = (result[col] - mean) / std
                    else:
                        result[f"{col}_scaled"] = 0
        
        logger.info(f"Transformed {len(result.columns)} features")
        return result
    
    def fit_transform(self, X: pd.DataFrame, y = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)


class DataValidator:
    """Validate data quality and schema."""
    
    def __init__(
        self,
        null_threshold: float = 0.5,
        duplicate_check: bool = True,
        schema_check: bool = True
    ):
        self.null_threshold = null_threshold
        self.duplicate_check = duplicate_check
        self.schema_check = schema_check
        self.validation_errors = []
    
    def validate(self, df: pd.DataFrame) -> bool:
        """Run all validation checks."""
        self.validation_errors = []
        
        if df.empty:
            self.validation_errors.append("DataFrame is empty")
            return False
        
        if self.schema_check:
            self._check_schema(df)
        
        if self.null_threshold < 1.0:
            self._check_nulls(df)
        
        if self.duplicate_check:
            self._check_duplicates(df)
        
        is_valid = len(self.validation_errors) == 0
        if not is_valid:
            logger.error(f"Validation failed: {self.validation_errors}")
        else:
            logger.info("Data validation passed")
        
        return is_valid
    
    def _check_schema(self, df: pd.DataFrame) -> None:
        """Check required columns exist."""
        required = {"user_id", "item_id", "timestamp", "event_type"}
        missing = required - set(df.columns)
        if missing:
            self.validation_errors.append(f"Missing columns: {missing}")
    
    def _check_nulls(self, df: pd.DataFrame) -> None:
        """Check null ratios."""
        null_ratios = df.isnull().sum() / len(df)
        high_null_cols = null_ratios[null_ratios > self.null_threshold]
        if not high_null_cols.empty:
            for col, ratio in high_null_cols.items():
                self.validation_errors.append(
                    f"Column '{col}' has {ratio:.2%} null values"
                )
    
    def _check_duplicates(self, df: pd.DataFrame) -> None:
        """Check for duplicates."""
        duplicates = df.duplicated(subset=["user_id", "item_id", "timestamp"], keep=False)
        dup_count = duplicates.sum()
        if dup_count > 0:
            logger.warning(f"Found {dup_count} duplicate records")


class DataCleaner:
    """Clean and preprocess raw data."""
    
    def __init__(
        self,
        fill_numerical: str = "median",
        fill_categorical: str = "unknown",
        remove_outliers: bool = True,
        outlier_std_threshold: float = 3.0
    ):
        self.fill_numerical = fill_numerical
        self.fill_categorical = fill_categorical
        self.remove_outliers = remove_outliers
        self.outlier_std_threshold = outlier_std_threshold
    
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply cleaning transformations."""
        logger.info("Cleaning data...")
        result = df.copy()
        
        # Handle timestamps
        result = self._normalize_timestamps(result)
        
        # Fill missing values
        result = self._fill_missing(result)
        
        # Remove outliers
        if self.remove_outliers:
            result = self._remove_outliers(result)
        
        # Normalize text fields
        result = self._normalize_text(result)
        
        logger.info(f"Cleaned data shape: {result.shape}")
        return result
    
    def _normalize_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize timestamp columns."""
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors='coerce')
            df["hour"] = df["timestamp"].dt.hour
            df["day_of_week"] = df["timestamp"].dt.dayofweek
            df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
        return df
    
    def _fill_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values."""
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        for col in numerical_cols:
            if df[col].isnull().any():
                if self.fill_numerical == "median":
                    df[col] = df[col].fillna(df[col].median())
                elif self.fill_numerical == "mean":
                    df[col] = df[col].fillna(df[col].mean())
                elif self.fill_numerical == "zero":
                    df[col] = df[col].fillna(0)
        
        for col in categorical_cols:
            if df[col].isnull().any():
                df[col] = df[col].fillna(self.fill_categorical)
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove statistical outliers."""
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            if col in ["user_id", "item_id"]:
                continue
            
            mean = df[col].mean()
            std = df[col].std()
            
            if std > 0:
                lower = mean - self.outlier_std_threshold * std
                upper = mean + self.outlier_std_threshold * std
                df = df[(df[col] >= lower) & (df[col] <= upper)]
        
        return df
    
    def _normalize_text(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize text fields."""
        text_cols = df.select_dtypes(include=['object']).columns
        for col in text_cols:
            if col in ["user_id", "item_id"]:
                df[col] = df[col].astype(str).str.strip().str.lower()
        return df


class FeatureHasher:
    """Hash features for dimensionality reduction and privacy."""
    
    def __init__(self, num_buckets: int = 10000):
        self.num_buckets = num_buckets
    
    def hash_features(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Hash specified columns."""
        result = df.copy()
        
        for col in columns:
            if col in result.columns:
                result[f"{col}_hashed"] = result[col].apply(self._hash_value)
        
        return result
    
    def _hash_value(self, value: Any) -> int:
        """Hash a single value."""
        hash_obj = hashlib.md5(str(value).encode())
        return int(hash_obj.hexdigest(), 16) % self.num_buckets


class ETLPipeline:
    """Main ETL pipeline orchestrator."""
    
    def __init__(
        self,
        source: BatchDataSource,
        sink: BatchDataSink,
        validator: Optional[DataValidator] = None,
        cleaner: Optional[DataCleaner] = None,
        feature_extractor: Optional[FeatureExtractor] = None
    ):
        self.source = source
        self.sink = sink
        self.validator = validator or DataValidator()
        self.cleaner = cleaner or DataCleaner()
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self._metrics = {}
    
    def run(self) -> Dict[str, Any]:
        """Execute the ETL pipeline."""
        logger.info("Starting ETL pipeline...")
        start_time = datetime.now()
        
        try:
            # Extract
            raw_data = self.source.read()
            self._metrics['records_extracted'] = len(raw_data)
            
            # Validate
            if not self.validator.validate(raw_data):
                raise ValueError(f"Data validation failed: {self.validator.validation_errors}")
            
            # Clean
            cleaned_data = self.cleaner.clean(raw_data)
            self._metrics['records_after_cleaning'] = len(cleaned_data)
            
            # Transform
            transformed_data = self.feature_extractor.fit_transform(cleaned_data)
            self._metrics['features_created'] = len(transformed_data.columns)
            
            # Load
            self.sink.write(transformed_data)
            self._metrics['records_loaded'] = len(transformed_data)
            
            # Calculate metrics
            end_time = datetime.now()
            self._metrics['duration_seconds'] = (end_time - start_time).total_seconds()
            self._metrics['status'] = 'success'
            self._metrics['timestamp'] = end_time.isoformat()
            
            logger.info(f"ETL pipeline completed successfully: {self._metrics}")
            return self._metrics
            
        except Exception as e:
            self._metrics['status'] = 'failed'
            self._metrics['error'] = str(e)
            self._metrics['timestamp'] = datetime.now().isoformat()
            logger.error(f"ETL pipeline failed: {e}")
            raise
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get pipeline execution metrics."""
        return self._metrics


class StreamingETLPipeline:
    """Streaming ETL pipeline for real-time processing."""
    
    def __init__(
        self,
        source: StreamingDataSource,
        sink: StreamingDataSink,
        cleaner: Optional[DataCleaner] = None,
        feature_extractor: Optional[FeatureExtractor] = None,
        window_size: int = 60
    ):
        self.source = source
        self.sink = sink
        self.cleaner = cleaner or DataCleaner()
        self.feature_extractor = feature_extractor
        self.window_size = window_size
        self._running = False
        self._processed_count = 0
    
    async def start(self) -> None:
        """Start the streaming pipeline."""
        logger.info("Starting streaming ETL pipeline...")
        self._running = True
        
        async for record in self.source.read_stream():
            if not self._running:
                break
            
            try:
                # Process single record
                df = pd.DataFrame([record])
                df = self.cleaner.clean(df)
                
                if self.feature_extractor:
                    df = self.feature_extractor.transform(df)
                
                # Write to sink
                await self.sink.write_async(df)
                self._processed_count += 1
                
                if self._processed_count % 1000 == 0:
                    logger.info(f"Processed {self._processed_count} records")
                    
            except Exception as e:
                logger.error(f"Error processing record: {e}")
                continue
        
        logger.info(f"Streaming pipeline stopped. Processed {self._processed_count} records")
    
    def stop(self) -> None:
        """Stop the streaming pipeline."""
        logger.info("Stopping streaming pipeline...")
        self._running = False
