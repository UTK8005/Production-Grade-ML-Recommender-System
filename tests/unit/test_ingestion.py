"""Unit tests for data ingestion module."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import tempfile
import json

from src.ingestion.data_sources import (
    BatchDataSource, StreamingDataSource,
    BatchDataSink, StreamingDataSink,
    DataSchema, MockKafkaConsumer, MockKafkaProducer
)
from src.ingestion.etl_pipeline import (
    FeatureExtractor, DataValidator, DataCleaner,
    FeatureHasher, ETLPipeline, StreamingETLPipeline
)


class TestDataSchema:
    """Test data schema validation."""
    
    def test_valid_schema(self):
        """Test valid data schema."""
        data = {
            "user_id": "user_123",
            "item_id": "item_456",
            "timestamp": "2024-01-01T12:00:00Z",
            "event_type": "click",
            "features": {"session_id": "abc123"}
        }
        schema = DataSchema(**data)
        
        assert schema.user_id == "user_123"
        assert schema.item_id == "item_456"
        assert schema.event_type == "click"
        assert isinstance(schema.timestamp, datetime)
    
    def test_invalid_schema_missing_field(self):
        """Test schema validation with missing required field."""
        data = {
            "user_id": "user_123",
            "item_id": "item_456",
            # Missing timestamp and event_type
        }
        
        with pytest.raises(Exception):
            DataSchema(**data)


class TestBatchDataSource:
    """Test batch data source."""
    
    @pytest.fixture
    def sample_parquet_file(self):
        """Create temporary parquet file for testing."""
        df = pd.DataFrame({
            'user_id': ['user_1', 'user_2', 'user_3'],
            'item_id': ['item_1', 'item_2', 'item_3'],
            'timestamp': ['2024-01-01', '2024-01-02', '2024-01-03'],
            'event_type': ['click', 'view', 'purchase']
        })
        
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as f:
            df.to_parquet(f.name, index=False)
            yield f.name
            Path(f.name).unlink()
    
    def test_read_parquet(self, sample_parquet_file):
        """Test reading parquet file."""
        source = BatchDataSource(sample_parquet_file, file_format='parquet')
        df = source.read()
        
        assert len(df) == 3
        assert 'user_id' in df.columns
        assert 'item_id' in df.columns
    
    def test_validate_success(self, sample_parquet_file):
        """Test successful validation."""
        source = BatchDataSource(sample_parquet_file, file_format='parquet')
        df = source.read()
        
        assert source.validate(df) is True
    
    def test_validate_failure_missing_columns(self):
        """Test validation with missing columns."""
        df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
        source = BatchDataSource("dummy", file_format='parquet')
        
        assert source.validate(df) is False


class TestStreamingDataSource:
    """Test streaming data source."""
    
    def test_mock_consumer(self):
        """Test mock Kafka consumer."""
        consumer = MockKafkaConsumer()
        
        # Should be iterable
        assert hasattr(consumer, '__iter__')
        assert hasattr(consumer, '__next__')
        
        # Should return mock messages
        message = next(consumer)
        assert hasattr(message, 'value')
        assert 'user_id' in message.value
    
    def test_validate_streaming_data(self):
        """Test streaming data validation."""
        source = StreamingDataSource(
            bootstrap_servers="localhost:9092",
            topic="test-topic",
            consumer_group="test-group"
        )
        
        # Valid data
        df = pd.DataFrame({
            'user_id': ['user_1'],
            'item_id': ['item_1'],
            'timestamp': [datetime.now().isoformat()],
            'event_type': ['click']
        })
        
        assert source.validate(df) is True
        
        # Empty data
        empty_df = pd.DataFrame()
        assert source.validate(empty_df) is False


class TestBatchDataSink:
    """Test batch data sink."""
    
    def test_write_parquet(self):
        """Test writing parquet file."""
        df = pd.DataFrame({
            'user_id': ['user_1', 'user_2'],
            'item_id': ['item_1', 'item_2'],
            'value': [1, 2]
        })
        
        with tempfile.TemporaryDirectory() as tmpdir:
            sink = BatchDataSink(tmpdir, file_format='parquet')
            sink.write(df)
            
            # Check file was created
            files = list(Path(tmpdir).glob('*.parquet'))
            assert len(files) > 0


class TestFeatureExtractor:
    """Test feature extraction."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            'user_id': ['user_1', 'user_2', 'user_3', 'user_1'],
            'item_id': ['item_1', 'item_2', 'item_3', 'item_1'],
            'age': [25, 30, 35, 25],
            'score': [1.0, 2.0, 3.0, 1.5],
            'category': ['A', 'B', 'A', 'C']
        })
    
    def test_fit_transform(self, sample_data):
        """Test fit and transform."""
        extractor = FeatureExtractor(
            categorical_features=['user_id', 'category'],
            numerical_features=['age', 'score']
        )
        
        result = extractor.fit_transform(sample_data)
        
        # Check encoded features were created
        assert 'user_id_encoded' in result.columns
        assert 'category_encoded' in result.columns
        assert 'age_scaled' in result.columns
        assert 'score_scaled' in result.columns
    
    def test_transform_unseen_categories(self, sample_data):
        """Test transform with unseen categories."""
        extractor = FeatureExtractor(
            categorical_features=['user_id', 'category'],
            numerical_features=['age']
        )
        
        extractor.fit(sample_data)
        
        # New data with unseen category
        new_data = pd.DataFrame({
            'user_id': ['user_new'],
            'category': ['Z'],  # Unseen category
            'age': [40]
        })
        
        result = extractor.transform(new_data)
        
        # Unseen categories should map to -1
        assert result['category_encoded'].iloc[0] == -1


class TestDataValidator:
    """Test data validation."""
    
    def test_validate_empty_dataframe(self):
        """Test validation of empty dataframe."""
        validator = DataValidator()
        df = pd.DataFrame()
        
        assert validator.validate(df) is False
        assert len(validator.validation_errors) > 0
    
    def test_validate_high_null_ratio(self):
        """Test validation with high null ratio."""
        validator = DataValidator(null_threshold=0.3)
        df = pd.DataFrame({
            'user_id': ['user_1', None, None, None],
            'item_id': ['item_1', 'item_2', 'item_3', 'item_4']
        })
        
        assert validator.validate(df) is False
        assert any('null' in err for err in validator.validation_errors)
    
    def test_validate_duplicates(self):
        """Test validation detects duplicates."""
        validator = DataValidator(duplicate_check=True)
        df = pd.DataFrame({
            'user_id': ['user_1', 'user_1'],
            'item_id': ['item_1', 'item_1'],
            'timestamp': ['2024-01-01', '2024-01-01'],
            'event_type': ['click', 'click']
        })
        
        # Should pass but log warning about duplicates
        assert validator.validate(df) is True


class TestDataCleaner:
    """Test data cleaning."""
    
    def test_fill_missing_numerical(self):
        """Test filling missing numerical values."""
        cleaner = DataCleaner(fill_numerical='median')
        df = pd.DataFrame({
            'age': [25, 30, None, 35, None]
        })
        
        result = cleaner.clean(df)
        
        # Nulls should be filled with median (30)
        assert result['age'].isnull().sum() == 0
        assert result['age'].iloc[2] == 30.0
    
    def test_fill_missing_categorical(self):
        """Test filling missing categorical values."""
        cleaner = DataCleaner(fill_categorical='unknown')
        df = pd.DataFrame({
            'category': ['A', None, 'B', None]
        })
        
        result = cleaner.clean(df)
        
        assert result['category'].isnull().sum() == 0
        assert result['category'].iloc[1] == 'unknown'
    
    def test_remove_outliers(self):
        """Test outlier removal."""
        cleaner = DataCleaner(remove_outliers=True, outlier_std_threshold=2.0)
        df = pd.DataFrame({
            'value': [1, 2, 3, 4, 5, 100]  # 100 is an outlier
        })
        
        result = cleaner.clean(df)
        
        # Outlier should be removed
        assert len(result) < len(df)
        assert 100 not in result['value'].values
    
    def test_normalize_timestamps(self):
        """Test timestamp normalization."""
        cleaner = DataCleaner()
        df = pd.DataFrame({
            'timestamp': ['2024-01-01 12:00:00', '2024-01-02 14:30:00']
        })
        
        result = cleaner.clean(df)
        
        assert 'hour' in result.columns
        assert 'day_of_week' in result.columns
        assert 'is_weekend' in result.columns


class TestFeatureHasher:
    """Test feature hashing."""
    
    def test_hash_features(self):
        """Test feature hashing."""
        hasher = FeatureHasher(num_buckets=1000)
        df = pd.DataFrame({
            'user_id': ['user_1', 'user_2'],
            'item_id': ['item_1', 'item_2']
        })
        
        result = hasher.hash_features(df, ['user_id', 'item_id'])
        
        assert 'user_id_hashed' in result.columns
        assert 'item_id_hashed' in result.columns
        
        # Hash values should be within bucket range
        assert result['user_id_hashed'].max() < 1000
        assert result['user_id_hashed'].min() >= 0


class TestETLPipeline:
    """Test ETL pipeline."""
    
    @pytest.fixture
    def sample_data_file(self):
        """Create sample data file."""
        df = pd.DataFrame({
            'user_id': ['user_1', 'user_2', 'user_3'],
            'item_id': ['item_1', 'item_2', 'item_3'],
            'timestamp': ['2024-01-01', '2024-01-02', '2024-01-03'],
            'event_type': ['click', 'view', 'purchase'],
            'age': [25, 30, 35],
            'score': [1.0, 2.0, 3.0]
        })
        
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as f:
            df.to_parquet(f.name, index=False)
            yield f.name
            Path(f.name).unlink()
    
    def test_run_pipeline(self, sample_data_file):
        """Test running complete ETL pipeline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            source = BatchDataSource(sample_data_file, file_format='parquet')
            sink = BatchDataSink(tmpdir, file_format='parquet')
            
            pipeline = ETLPipeline(source, sink)
            metrics = pipeline.run()
            
            assert metrics['status'] == 'success'
            assert metrics['records_extracted'] == 3
            assert 'records_loaded' in metrics
            
            # Check output file was created
            files = list(Path(tmpdir).glob('*.parquet'))
            assert len(files) > 0
    
    def test_pipeline_metrics(self, sample_data_file):
        """Test pipeline metrics collection."""
        with tempfile.TemporaryDirectory() as tmpdir:
            source = BatchDataSource(sample_data_file, file_format='parquet')
            sink = BatchDataSink(tmpdir, file_format='parquet')
            
            pipeline = ETLPipeline(source, sink)
            pipeline.run()
            
            metrics = pipeline.get_metrics()
            
            assert 'duration_seconds' in metrics
            assert 'features_created' in metrics
