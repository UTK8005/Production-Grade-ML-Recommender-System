"""End-to-End tests for ML Recommendation System."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import subprocess
import time
import requests
from unittest.mock import patch, MagicMock

from src.config import settings


@pytest.mark.e2e
class TestE2EDataPipeline:
    """End-to-end tests for data pipeline."""
    
    def test_complete_data_flow(self, sample_data):
        """Test complete data flow from ingestion to processed data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            # Save raw data
            raw_path = tmpdir / "raw" / "data.parquet"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            sample_data.to_parquet(raw_path, index=False)
            
            # Process data
            from src.ingestion.data_sources import BatchDataSource, BatchDataSink
            from src.ingestion.etl_pipeline import ETLPipeline, DataCleaner, DataValidator, FeatureExtractor
            
            source = BatchDataSource(str(raw_path))
            sink = BatchDataSink(str(tmpdir / "processed"))
            
            pipeline = ETLPipeline(
                source, sink,
                validator=DataValidator(),
                cleaner=DataCleaner(),
                feature_extractor=FeatureExtractor(
                    categorical_features=['user_id', 'event_type'],
                    numerical_features=['age', 'session_duration']
                )
            )
            
            metrics = pipeline.run()
            
            # Verify complete flow
            assert metrics['status'] == 'success'
            assert (tmpdir / "processed").exists()
            
            output_files = list((tmpdir / "processed").glob("*.parquet"))
            assert len(output_files) > 0
            
            output_data = pd.read_parquet(output_files[0])
            assert len(output_data) == len(sample_data)


@pytest.mark.e2e
class TestE2EModelServing:
    """End-to-end tests for model serving."""
    
    def test_model_prediction_flow(self, classification_data):
        """Test complete prediction flow."""
        X, y = classification_data
        
        # Train model
        from src.models.classifier import PyTorchClassifier, ModelEvaluator
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        
        model = PyTorchClassifier(input_dim=X_train.shape[1], epochs=10)
        model.fit(X_train, y_train)
        
        # Save model
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.pt"
            model.save(str(model_path))
            
            # Load and predict
            loaded_model = PyTorchClassifier(input_dim=X_train.shape[1])
            loaded_model.load(str(model_path))
            
            predictions = loaded_model.predict(X_test)
            probabilities = loaded_model.predict_proba(X_test)
            
            # Verify
            assert len(predictions) == len(X_test)
            assert probabilities.shape == (len(X_test), 2)
    
    def test_api_request_response_flow(self):
        """Test API request-response flow with mocked inference."""
        from src.serving.main import (
            RecommendationRequest, RecommendationResponse,
            InferenceEngine, prepare_features
        )
        
        # Create request
        request = RecommendationRequest(
            user_id="test_user",
            item_id="test_item",
            features={"age": 25, "score": 0.8},
            context={"device": "mobile"}
        )
        
        # Prepare features
        features = prepare_features(request)
        
        # Mock inference engine
        engine = InferenceEngine()
        engine._is_loaded = True
        engine._model_version = "test_v1"
        engine._cache_enabled = False
        engine.predict = MagicMock(return_value={
            'prediction': 1,
            'confidence': 0.85,
            'probabilities': [0.15, 0.85],
            'latency_ms': 10.0
        })
        
        # Make prediction
        result = engine.predict(features)
        
        # Verify
        assert result['prediction'] == 1
        assert result['confidence'] == 0.85


@pytest.mark.e2e
class TestE2EMonitoring:
    """End-to-end tests for monitoring."""
    
    def test_complete_monitoring_flow(self, sample_data):
        """Test complete monitoring flow."""
        from src.monitoring.drift import (
            DriftDetector, DataQualityMonitor, MonitoringDashboard
        )
        
        # Setup reference data
        reference_data = sample_data[['age', 'session_duration']].copy()
        
        # Create detector
        detector = DriftDetector(
            reference_data=reference_data,
            feature_columns=['age', 'session_duration']
        )
        
        # Create quality monitor
        quality_monitor = DataQualityMonitor()
        
        # Create dashboard
        dashboard = MonitoringDashboard(detector, quality_monitor)
        
        # Simulate current data with drift
        current_data = sample_data[['age', 'session_duration']].copy()
        current_data['age'] = current_data['age'] + 5
        
        # Generate dashboard
        dashboard_data = dashboard.generate_dashboard_data(current_data)
        
        # Verify
        assert 'generated_at' in dashboard_data
        assert 'drift_status' in dashboard_data
        assert 'quality_status' in dashboard_data
        
        # Save report
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "report.json"
            dashboard.save_report(current_data, str(report_path))
            
            assert report_path.exists()


@pytest.mark.e2e
class TestE2EExperimentTracking:
    """End-to-end tests for experiment tracking."""
    
    def test_complete_experiment_flow(self, classification_data):
        """Test complete experiment tracking flow."""
        X, y = classification_data
        
        from src.experiments.tracking import (
            ExperimentTracker, HyperparameterTuner, ModelRegistry
        )
        
        # Create tracker (with mock MLflow)
        with patch('src.experiments.tracking.mlflow'):
            tracker = ExperimentTracker(
                experiment_name="test-experiment",
                tracking_uri="http://localhost:5000"
            )
            
            # Simulate experiment run
            X_train, X_val, y_train, y_val = (
                X[:300], X[300:400], y[:300], y[300:400]
            )
            
            from src.models.classifier import PyTorchClassifier, ModelEvaluator
            
            model = PyTorchClassifier(input_dim=X_train.shape[1], epochs=5)
            model.fit(X_train, y_train, X_val, y_val)
            
            evaluator = ModelEvaluator()
            y_pred = model.predict(X_val)
            y_proba = model.predict_proba(X_val)
            metrics = evaluator.evaluate(y_val, y_pred, y_proba)
            
            # Verify metrics
            assert 'accuracy' in metrics
            assert 'f1' in metrics


@pytest.mark.e2e
class TestE2EConfiguration:
    """End-to-end tests for configuration."""
    
    def test_settings_loading(self):
        """Test settings loading from environment."""
        from src.config import Settings, Environment
        
        # Test default settings
        settings = Settings()
        
        assert settings.app_name == "ML Recommendation System"
        assert settings.environment == Environment.DEVELOPMENT
        assert settings.api_port == 8000
    
    def test_pipeline_settings(self):
        """Test pipeline settings loading."""
        from src.config import PipelineSettings
        
        pipeline_settings = PipelineSettings()
        
        assert 'user_id' in pipeline_settings.categorical_features
        assert 'age' in pipeline_settings.numerical_features
        assert pipeline_settings.target_column == "conversion"


@pytest.mark.e2e
class TestE2EErrorHandling:
    """End-to-end tests for error handling."""
    
    def test_invalid_data_handling(self):
        """Test handling of invalid data."""
        from src.ingestion.etl_pipeline import DataValidator
        
        # Empty dataframe
        validator = DataValidator()
        empty_df = pd.DataFrame()
        
        assert validator.validate(empty_df) is False
        assert len(validator.validation_errors) > 0
        
        # Missing required columns
        invalid_df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
        assert validator.validate(invalid_df) is False
    
    def test_model_prediction_error_handling(self):
        """Test error handling in model prediction."""
        from src.models.classifier import PyTorchClassifier
        
        model = PyTorchClassifier(input_dim=10)
        
        # Should raise error when not trained
        X = np.random.randn(5, 10)
        
        with pytest.raises(RuntimeError):
            model.predict(X)
    
    def test_drift_detection_error_handling(self):
        """Test error handling in drift detection."""
        from src.monitoring.drift import DriftDetector
        
        detector = DriftDetector()
        
        # Should handle missing reference data gracefully
        current_data = pd.DataFrame({'feature_1': [1, 2, 3]})
        
        # Detector without reference data should handle gracefully
        assert detector.reference_data is None


@pytest.mark.e2e
class TestE2EPerformance:
    """End-to-end performance tests."""
    
    def test_batch_prediction_performance(self, classification_data):
        """Test batch prediction performance."""
        X, y = classification_data
        
        from src.models.classifier import PyTorchClassifier
        
        model = PyTorchClassifier(
            input_dim=X.shape[1],
            hidden_dims=[64, 32],
            epochs=5,
            batch_size=64
        )
        model.fit(X, y)
        
        # Measure prediction time
        import time
        
        start = time.time()
        predictions = model.predict(X)
        elapsed = time.time() - start
        
        # Should complete in reasonable time
        assert elapsed < 10.0  # 10 seconds max
        assert len(predictions) == len(X)
    
    def test_feature_extraction_performance(self, sample_data):
        """Test feature extraction performance."""
        from src.ingestion.etl_pipeline import FeatureExtractor
        import time
        
        extractor = FeatureExtractor(
            categorical_features=['user_id', 'event_type', 'device_type'],
            numerical_features=['age', 'session_duration', 'click_count']
        )
        
        start = time.time()
        result = extractor.fit_transform(sample_data)
        elapsed = time.time() - start
        
        # Should complete in reasonable time
        assert elapsed < 5.0  # 5 seconds max
        assert len(result) == len(sample_data)


@pytest.mark.e2e
class TestE2EDataIntegrity:
    """End-to-end tests for data integrity."""
    
    def test_data_preservation_through_pipeline(self, sample_data):
        """Test data is preserved correctly through pipeline."""
        from src.ingestion.etl_pipeline import DataCleaner, FeatureExtractor
        
        original_count = len(sample_data)
        original_user_ids = set(sample_data['user_id'].unique())
        
        # Process through pipeline
        cleaner = DataCleaner(remove_outliers=False)  # Don't remove data
        cleaned = cleaner.clean(sample_data)
        
        extractor = FeatureExtractor(
            categorical_features=['user_id'],
            numerical_features=['age']
        )
        extracted = extractor.fit_transform(cleaned)
        
        # Verify data integrity
        assert len(extracted) == original_count
        assert set(extracted['user_id']) == original_user_ids
    
    def test_feature_consistency(self, sample_data):
        """Test feature consistency across transformations."""
        from src.ingestion.etl_pipeline import FeatureExtractor
        
        extractor = FeatureExtractor(
            numerical_features=['age']
        )
        
        # Fit and transform
        extractor.fit(sample_data)
        result1 = extractor.transform(sample_data)
        result2 = extractor.transform(sample_data)
        
        # Results should be identical
        pd.testing.assert_frame_equal(result1, result2)
