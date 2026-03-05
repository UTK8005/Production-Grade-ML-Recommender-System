"""Unit tests for drift detection and monitoring."""
import pytest
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import tempfile

from src.monitoring.drift import (
    DriftDetector,
    PredictionDriftDetector,
    DataQualityMonitor,
    MonitoringDashboard
)


class TestDriftDetector:
    """Test drift detection."""
    
    @pytest.fixture
    def reference_data(self):
        """Create reference data."""
        np.random.seed(42)
        return pd.DataFrame({
            'feature_1': np.random.randn(1000) + 10,
            'feature_2': np.random.randn(1000) * 5,
            'feature_3': np.random.randint(0, 10, 1000),
            'target': np.random.randint(0, 2, 1000)
        })
    
    @pytest.fixture
    def current_data(self):
        """Create current data with drift."""
        np.random.seed(123)
        return pd.DataFrame({
            'feature_1': np.random.randn(1000) + 12,  # Shifted mean
            'feature_2': np.random.randn(1000) * 8,   # Changed variance
            'feature_3': np.random.randint(0, 10, 1000),
            'target': np.random.randint(0, 2, 1000)
        })
    
    def test_detector_initialization(self, reference_data):
        """Test detector initialization."""
        detector = DriftDetector(
            reference_data=reference_data,
            feature_columns=['feature_1', 'feature_2']
        )
        
        assert detector.reference_data is not None
        assert detector._reference_stats is not None
        assert 'mean' in detector._reference_stats
    
    def test_set_reference_data(self):
        """Test setting reference data."""
        detector = DriftDetector()
        reference_data = pd.DataFrame({'feature_1': [1, 2, 3]})
        
        detector.set_reference_data(reference_data)
        
        assert detector.reference_data is not None
        assert len(detector.reference_data) == 3
    
    def test_save_load_reference_data(self, reference_data):
        """Test saving and loading reference data."""
        detector = DriftDetector(
            reference_data=reference_data,
            feature_columns=['feature_1']
        )
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "reference.parquet"
            detector.save_reference_data(str(path))
            
            # Load detector
            loaded_detector = DriftDetector.load_reference_data(str(path))
            
            assert loaded_detector.reference_data is not None
            assert len(loaded_detector.reference_data) == len(reference_data)
    
    def test_detect_drift_statistical(self, reference_data, current_data):
        """Test statistical drift detection."""
        detector = DriftDetector(
            reference_data=reference_data,
            feature_columns=['feature_1', 'feature_2'],
            drift_threshold=0.1
        )
        
        results = detector.detect_drift(current_data, method='statistical')
        
        assert 'drift_detected' in results
        assert 'drifted_columns' in results
        assert 'p_values' in results
        assert 'timestamp' in results
    
    def test_detect_drift_evidently(self, reference_data, current_data):
        """Test Evidently-based drift detection."""
        detector = DriftDetector(
            reference_data=reference_data,
            feature_columns=['feature_1', 'feature_2'],
            drift_threshold=0.1
        )
        
        results = detector.detect_drift(current_data, method='evidently')
        
        assert 'drift_detected' in results
        assert 'drifted_columns' in results
        assert 'drift_scores' in results
    
    def test_compute_psi(self, reference_data, current_data):
        """Test PSI computation."""
        detector = DriftDetector(
            reference_data=reference_data,
            feature_columns=['feature_1', 'feature_2']
        )
        
        psi_scores = detector.compute_psi(current_data)
        
        assert isinstance(psi_scores, dict)
        assert 'feature_1' in psi_scores
        assert 'feature_2' in psi_scores
        
        # PSI should be positive
        assert all(v >= 0 for v in psi_scores.values())
    
    def test_no_drift_detected(self):
        """Test when no drift is present."""
        np.random.seed(42)
        reference_data = pd.DataFrame({
            'feature_1': np.random.randn(1000)
        })
        current_data = pd.DataFrame({
            'feature_1': np.random.randn(1000)
        })
        
        detector = DriftDetector(
            reference_data=reference_data,
            feature_columns=['feature_1']
        )
        
        results = detector.detect_drift(current_data, method='statistical')
        
        # With same distribution, drift should not be detected
        assert results['drift_detected'] is False or len(results['drifted_columns']) == 0


class TestPredictionDriftDetector:
    """Test prediction drift detection."""
    
    def test_add_predictions(self):
        """Test adding predictions to buffer."""
        detector = PredictionDriftDetector(window_size=100)
        
        predictions = np.array([0, 1, 1, 0, 1])
        confidences = np.array([0.9, 0.8, 0.7, 0.6, 0.95])
        
        detector.add_predictions(predictions, confidences)
        
        assert len(detector._prediction_buffer) == 5
        assert len(detector._confidence_buffer) == 5
    
    def test_window_size_maintenance(self):
        """Test window size is maintained."""
        detector = PredictionDriftDetector(window_size=50)
        
        # Add more predictions than window size
        predictions = np.random.randint(0, 2, 100)
        confidences = np.random.rand(100)
        
        detector.add_predictions(predictions, confidences)
        
        assert len(detector._prediction_buffer) == 50
        assert len(detector._confidence_buffer) == 50
    
    def test_confidence_drift_detection(self):
        """Test confidence drift detection."""
        detector = PredictionDriftDetector(window_size=200)
        
        # Add historical predictions with high confidence
        historical_preds = np.random.randint(0, 2, 150)
        historical_conf = np.random.rand(150) * 0.3 + 0.7  # High confidence
        
        # Add recent predictions with low confidence
        recent_preds = np.random.randint(0, 2, 50)
        recent_conf = np.random.rand(50) * 0.3 + 0.3  # Low confidence
        
        detector.add_predictions(historical_preds, historical_conf)
        detector.add_predictions(recent_preds, recent_conf)
        
        results = detector.detect_confidence_drift()
        
        assert 'drift_detected' in results
        assert 'mean_confidence_recent' in results
        assert 'mean_confidence_historical' in results
    
    def test_class_imbalance_drift(self):
        """Test class imbalance drift detection."""
        detector = PredictionDriftDetector(window_size=200)
        
        # Add balanced historical predictions
        historical_preds = np.array([0] * 75 + [1] * 75)
        historical_conf = np.random.rand(150)
        
        # Add imbalanced recent predictions
        recent_preds = np.array([1] * 50)  # All positive
        recent_conf = np.random.rand(50)
        
        detector.add_predictions(historical_preds, historical_conf)
        detector.add_predictions(recent_preds, recent_conf)
        
        results = detector.detect_class_imbalance_drift()
        
        assert 'drift_detected' in results
        assert 'positive_ratio_recent' in results
        assert 'positive_ratio_historical' in results


class TestDataQualityMonitor:
    """Test data quality monitoring."""
    
    def test_check_quality_basic(self):
        """Test basic quality check."""
        monitor = DataQualityMonitor()
        data = pd.DataFrame({
            'col1': [1, 2, 3, 4, 5],
            'col2': ['a', 'b', 'c', 'd', 'e']
        })
        
        report = monitor.check_quality(data)
        
        assert report['row_count'] == 5
        assert report['column_count'] == 2
        assert 'missing_values' in report
        assert 'quality_score' in report
        assert report['quality_score'] == 100.0  # No issues
    
    def test_check_quality_with_missing_values(self):
        """Test quality check with missing values."""
        monitor = DataQualityMonitor()
        data = pd.DataFrame({
            'col1': [1, 2, None, 4, None],
            'col2': ['a', 'b', 'c', None, 'e']
        })
        
        report = monitor.check_quality(data)
        
        assert report['missing_values']['col1']['count'] == 2
        assert report['missing_values']['col2']['count'] == 1
        assert report['quality_score'] < 100.0
    
    def test_check_quality_with_duplicates(self):
        """Test quality check with duplicates."""
        monitor = DataQualityMonitor()
        data = pd.DataFrame({
            'col1': [1, 1, 1, 2, 3],
            'col2': ['a', 'a', 'a', 'b', 'c']
        })
        
        report = monitor.check_quality(data)
        
        assert report['duplicate_rows'] == 2
    
    def test_check_quality_with_outliers(self):
        """Test quality check with outliers."""
        monitor = DataQualityMonitor()
        data = pd.DataFrame({
            'value': [1, 2, 3, 4, 5, 1000]  # 1000 is outlier
        })
        
        report = monitor.check_quality(data)
        
        assert 'outliers' in report
        assert 'value' in report['outliers']
        assert report['outliers']['value']['count'] >= 1
    
    def test_quality_trend(self):
        """Test quality trend tracking."""
        monitor = DataQualityMonitor()
        
        # Run multiple quality checks
        for i in range(5):
            data = pd.DataFrame({
                'col1': list(range(i * 10, (i + 1) * 10))
            })
            monitor.check_quality(data)
        
        trend = monitor.get_quality_trend()
        
        assert len(trend) == 5
        assert 'quality_score' in trend.columns
        assert 'timestamp' in trend.columns
    
    def test_run_tests(self):
        """Test running Evidently test suite."""
        monitor = DataQualityMonitor()
        data = pd.DataFrame({
            'feature_1': np.random.randn(100),
            'feature_2': np.random.randn(100)
        })
        
        results = monitor.run_tests(data)
        
        assert isinstance(results, dict)


class TestMonitoringDashboard:
    """Test monitoring dashboard."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for dashboard."""
        return pd.DataFrame({
            'feature_1': np.random.randn(100),
            'feature_2': np.random.randn(100),
            'timestamp': pd.date_range('2024-01-01', periods=100)
        })
    
    def test_generate_dashboard_data(self, sample_data):
        """Test dashboard data generation."""
        drift_detector = DriftDetector(
            reference_data=sample_data.copy(),
            feature_columns=['feature_1', 'feature_2']
        )
        quality_monitor = DataQualityMonitor()
        
        dashboard = MonitoringDashboard(drift_detector, quality_monitor)
        result = dashboard.generate_dashboard_data(sample_data)
        
        assert 'generated_at' in result
        assert 'data_summary' in result
        assert 'drift_status' in result
        assert 'quality_status' in result
        assert 'quality_trend' in result
    
    def test_save_report(self, sample_data):
        """Test saving monitoring report."""
        drift_detector = DriftDetector(
            reference_data=sample_data.copy(),
            feature_columns=['feature_1', 'feature_2']
        )
        quality_monitor = DataQualityMonitor()
        
        dashboard = MonitoringDashboard(drift_detector, quality_monitor)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.json"
            dashboard.save_report(sample_data, str(path))
            
            assert path.exists()


class TestCreateDriftDetector:
    """Test drift detector factory."""
    
    def test_create_without_reference(self):
        """Test creating detector without reference data."""
        detector = DriftDetector(feature_columns=['feature_1'])
        
        assert detector.reference_data is None
        assert detector.feature_columns == ['feature_1']
    
    def test_create_with_reference_path(self, reference_data_fixture):
        """Test creating detector from reference file."""
        reference_data = reference_data_fixture
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "reference.parquet"
            reference_data.to_parquet(path)
            
            detector = DriftDetector.load_reference_data(str(path))
            
            assert detector.reference_data is not None


@pytest.fixture
def reference_data_fixture():
    """Fixture for reference data."""
    return pd.DataFrame({
        'feature_1': np.random.randn(100),
        'feature_2': np.random.randn(100)
    })
