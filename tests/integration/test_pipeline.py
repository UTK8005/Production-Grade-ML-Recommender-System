"""Integration tests for ML Recommendation System."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import time

from src.ingestion.data_sources import BatchDataSource, BatchDataSink
from src.ingestion.etl_pipeline import ETLPipeline, FeatureExtractor, DataCleaner, DataValidator
from src.preprocessing.feature_engineering import PreprocessingPipeline, InteractionFeatures
from src.models.classifier import PyTorchClassifier, ModelEvaluator, create_default_classifier
from src.monitoring.drift import DriftDetector, DataQualityMonitor


@pytest.mark.integration
class TestBatchPipelineIntegration:
    """Integration tests for batch processing pipeline."""
    
    def test_end_to_end_batch_processing(self, temp_data_dir):
        """Test complete batch processing from raw data to processed output."""
        # Setup
        source_path = temp_data_dir / "data.parquet"
        
        with tempfile.TemporaryDirectory() as tmpdir:
            sink_path = Path(tmpdir)
            
            # Create pipeline components
            source = BatchDataSource(str(source_path), file_format='parquet')
            sink = BatchDataSink(str(sink_path), file_format='parquet')
            validator = DataValidator()
            cleaner = DataCleaner()
            feature_extractor = FeatureExtractor(
                categorical_features=['user_id', 'event_type', 'device_type'],
                numerical_features=['age', 'session_duration', 'click_count']
            )
            
            # Run pipeline
            pipeline = ETLPipeline(source, sink, validator, cleaner, feature_extractor)
            metrics = pipeline.run()
            
            # Verify results
            assert metrics['status'] == 'success'
            assert metrics['records_extracted'] > 0
            assert metrics['records_loaded'] > 0
            
            # Verify output file exists
            output_files = list(sink_path.glob("*.parquet"))
            assert len(output_files) > 0
            
            # Verify output data
            output_df = pd.read_parquet(output_files[0])
            assert len(output_df) > 0
            assert 'age_scaled' in output_df.columns or 'user_id_encoded' in output_df.columns


@pytest.mark.integration
class TestPreprocessingIntegration:
    """Integration tests for preprocessing pipeline."""
    
    def test_preprocessing_with_interaction_features(self, sample_data):
        """Test preprocessing with interaction feature generation."""
        # Generate interaction features
        interaction_gen = InteractionFeatures()
        data_with_interactions = interaction_gen.generate(sample_data)
        
        # Create preprocessing pipeline
        preprocessor = PreprocessingPipeline(
            user_features=['user_id', 'age'],
            item_features=['item_id', 'category'],
            context_features=['event_type', 'device_type']
        )
        
        # Fit and transform
        processed = preprocessor.fit_transform(data_with_interactions)
        
        # Verify results
        assert len(processed) == len(sample_data)
        assert 'user_id_encoded' in processed.columns
        assert 'age_scaled' in processed.columns
        
        # Verify interaction features exist
        assert 'interaction_count' in processed.columns or 'user_total_interactions' in processed.columns


@pytest.mark.integration
class TestModelTrainingIntegration:
    """Integration tests for model training."""
    
    def test_train_evaluate_save_cycle(self, classification_data):
        """Test complete training, evaluation, and saving cycle."""
        X, y = classification_data
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.1, random_state=42
        )
        
        # Create and train model
        model = create_default_classifier(input_dim=X_train.shape[1])
        model.fit(X_train, y_train, X_val, y_val)
        
        # Evaluate
        evaluator = ModelEvaluator()
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        metrics = evaluator.evaluate(y_test, y_pred, y_proba)
        
        # Verify metrics are reasonable
        assert metrics['accuracy'] > 0.5  # Better than random
        assert metrics['roc_auc'] > 0.5
        
        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.pt"
            model.save(str(model_path))
            
            # Load and verify predictions match
            loaded_model = PyTorchClassifier(input_dim=X_train.shape[1])
            loaded_model.load(str(model_path))
            
            y_pred_loaded = loaded_model.predict(X_test)
            assert np.array_equal(y_pred, y_pred_loaded)


@pytest.mark.integration
class TestDriftDetectionIntegration:
    """Integration tests for drift detection."""
    
    def test_drift_detection_pipeline(self, sample_data):
        """Test drift detection with realistic data."""
        # Create reference data
        reference_data = sample_data[['age', 'session_duration', 'click_count']].copy()
        
        # Create current data with drift
        current_data = reference_data.copy()
        current_data['age'] = current_data['age'] + 10  # Age drift
        
        # Setup detector
        detector = DriftDetector(
            reference_data=reference_data,
            feature_columns=['age', 'session_duration', 'click_count']
        )
        
        # Detect drift
        results = detector.detect_drift(current_data, method='statistical')
        
        # Verify results
        assert 'drift_detected' in results
        assert 'drifted_columns' in results
        
        # Age should be detected as drifted
        assert 'age' in results['drifted_columns']
    
    def test_quality_monitoring_pipeline(self, sample_data):
        """Test data quality monitoring pipeline."""
        monitor = DataQualityMonitor()
        
        # Add some data quality issues
        data_with_issues = sample_data.copy()
        data_with_issues.loc[data_with_issues.sample(frac=0.1).index, 'age'] = np.nan
        data_with_issues.loc[data_with_issues.sample(frac=0.05).index, 'conversion'] = None
        
        # Run quality check
        report = monitor.check_quality(data_with_issues)
        
        # Verify report
        assert report['row_count'] == len(sample_data)
        assert report['missing_values']['age']['count'] > 0
        assert report['quality_score'] < 100.0
        
        # Get trend
        trend = monitor.get_quality_trend()
        assert len(trend) == 1


@pytest.mark.integration
class TestFullPipelineIntegration:
    """End-to-end integration tests for complete pipeline."""
    
    def test_complete_ml_pipeline(self, temp_data_dir):
        """Test complete ML pipeline from raw data to predictions."""
        # Step 1: Load and process data
        source_path = temp_data_dir / "data.parquet"
        raw_data = pd.read_parquet(source_path)
        
        # Step 2: Feature engineering
        interaction_gen = InteractionFeatures()
        data_with_features = interaction_gen.generate(raw_data)
        
        # Step 3: Preprocessing
        preprocessor = PreprocessingPipeline(
            user_features=['user_id', 'age'],
            item_features=['item_id'],
            context_features=['event_type', 'device_type']
        )
        processed_data = preprocessor.fit_transform(data_with_features)
        
        # Step 4: Prepare training data
        feature_cols = [col for col in processed_data.columns 
                       if col not in ['user_id', 'item_id', 'timestamp', 
                                     'event_type', 'device_type', 'category',
                                     'conversion'] 
                       and not processed_data[col].isnull().all()]
        
        # Ensure we have features
        if not feature_cols:
            feature_cols = ['age', 'session_duration', 'click_count']
        
        X = processed_data[feature_cols].fillna(0).values
        y = processed_data['conversion'].values
        
        # Step 5: Train model
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        model = create_default_classifier(input_dim=X_train.shape[1])
        model.fit(X_train, y_train)
        
        # Step 6: Make predictions
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        
        # Verify
        assert len(predictions) == len(X_test)
        assert probabilities.shape == (len(X_test), 2)
        assert all(p in [0, 1] for p in predictions)
        
        # Step 7: Drift detection setup
        detector = DriftDetector(
            reference_data=pd.DataFrame(X_train, columns=feature_cols),
            feature_columns=feature_cols[:5]  # Use first 5 features
        )
        
        # Check for drift in test set
        drift_results = detector.detect_drift(
            pd.DataFrame(X_test, columns=feature_cols),
            method='statistical'
        )
        
        assert 'drift_detected' in drift_results


@pytest.mark.integration
class TestPreprocessingSaveLoad:
    """Test preprocessing pipeline persistence."""
    
    def test_preprocessor_save_load_cycle(self, sample_data):
        """Test saving and loading preprocessor."""
        preprocessor = PreprocessingPipeline(
            user_features=['user_id', 'age'],
            item_features=['item_id'],
            context_features=['event_type']
        )
        
        # Fit on data
        preprocessor.fit(sample_data)
        
        # Transform
        result1 = preprocessor.transform(sample_data)
        
        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "preprocessor.pkl"
            preprocessor.save(str(path))
            
            loaded_preprocessor = PreprocessingPipeline.load(str(path))
            
            # Transform with loaded preprocessor
            result2 = loaded_preprocessor.transform(sample_data)
            
            # Results should match
            pd.testing.assert_frame_equal(result1, result2)


@pytest.mark.slow
@pytest.mark.integration
class TestLargeDataProcessing:
    """Integration tests with large datasets."""
    
    def test_process_large_dataset(self):
        """Test processing large dataset."""
        np.random.seed(42)
        n_samples = 50000
        
        # Create large dataset
        large_data = pd.DataFrame({
            'user_id': [f'user_{i}' for i in range(n_samples)],
            'item_id': [f'item_{i % 1000}' for i in range(n_samples)],
            'timestamp': pd.date_range('2024-01-01', periods=n_samples, freq='T'),
            'event_type': np.random.choice(['click', 'view', 'purchase'], n_samples),
            'age': np.random.randint(18, 70, n_samples),
            'session_duration': np.random.exponential(300, n_samples),
            'conversion': np.random.randint(0, 2, n_samples)
        })
        
        # Process with pipeline
        cleaner = DataCleaner()
        cleaned_data = cleaner.clean(large_data)
        
        feature_extractor = FeatureExtractor(
            categorical_features=['user_id', 'event_type'],
            numerical_features=['age', 'session_duration']
        )
        
        extracted = feature_extractor.fit_transform(cleaned_data)
        
        # Verify
        assert len(extracted) == n_samples
        assert 'age_scaled' in extracted.columns
        assert 'user_id_encoded' in extracted.columns
