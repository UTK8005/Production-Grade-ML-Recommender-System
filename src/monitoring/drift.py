"""Drift detection and monitoring module."""
import logging
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from datetime import datetime
import json
import pickle

import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metrics import (
    DataDriftTable,
    DataDriftPreset,
    ColumnDriftMetric,
    DatasetDriftMetric,
    RegressionQualityMetric,
    ClassificationQualityMetric,
    ClassificationConfusionMatrix,
    ClassificationPRCurve,
    ClassificationROCCurve
)
from evidently.test_suite import TestSuite
from evidently.tests import (
    TestColumnDrift,
    TestNumberOfDriftedColumns,
    TestValueList,
    TestColumnsType,
    TestNumberOfDuplicatedColumns,
    TestNumberOfMissingValues,
    TestShareOfMissingValues
)

from src.config import settings

logger = logging.getLogger(__name__)


class DriftDetector:
    """Detect data and prediction drift."""
    
    def __init__(
        self,
        reference_data: Optional[pd.DataFrame] = None,
        drift_threshold: float = 0.1,
        feature_columns: Optional[List[str]] = None
    ):
        self.reference_data = reference_data
        self.drift_threshold = drift_threshold
        self.feature_columns = feature_columns or []
        self._reference_stats = None
        
        if reference_data is not None:
            self._compute_reference_stats()
    
    def _compute_reference_stats(self) -> None:
        """Compute reference statistics."""
        self._reference_stats = {
            'mean': self.reference_data[self.feature_columns].mean(),
            'std': self.reference_data[self.feature_columns].std(),
            'median': self.reference_data[self.feature_columns].median(),
            'quantiles': self.reference_data[self.feature_columns].quantile([0.25, 0.5, 0.75])
        }
        logger.info("Reference statistics computed")
    
    def set_reference_data(self, data: pd.DataFrame) -> None:
        """Set new reference data."""
        self.reference_data = data
        self._compute_reference_stats()
    
    def save_reference_data(self, path: str) -> None:
        """Save reference data to disk."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.reference_data.to_parquet(save_path, index=False)
        logger.info(f"Reference data saved to {path}")
    
    @classmethod
    def load_reference_data(cls, path: str) -> 'DriftDetector':
        """Load reference data from disk."""
        data = pd.read_parquet(path)
        return cls(reference_data=data)
    
    def detect_drift(
        self,
        current_data: pd.DataFrame,
        method: str = "evidently"
    ) -> Dict[str, Any]:
        """Detect drift between reference and current data."""
        logger.info("Detecting drift...")
        
        if method == "evidently":
            return self._detect_drift_evidently(current_data)
        elif method == "statistical":
            return self._detect_drift_statistical(current_data)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _detect_drift_evidently(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """Detect drift using Evidently AI."""
        column_mapping = ColumnMapping(
            target=None,
            prediction=None,
            numerical_features=self.feature_columns
        )
        
        # Create drift report
        report = Report(metrics=[
            DatasetDriftMetric(),
            ColumnDriftMetric(column_name=col) 
            for col in self.feature_columns
        ])
        
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=column_mapping
        )
        
        # Get results
        results = report.as_dict()
        
        # Parse drift results
        drift_results = {
            'drift_detected': False,
            'drifted_columns': [],
            'drift_scores': {},
            'timestamp': datetime.now().isoformat()
        }
        
        if 'metrics' in results:
            for metric in results['metrics']:
                if 'drift_share' in metric:
                    drift_share = metric['drift_share']
                    if drift_share > self.drift_threshold:
                        drift_results['drift_detected'] = True
                        drift_results['drifted_columns'].append(metric.get('column_name', 'unknown'))
                    drift_results['drift_scores'][metric.get('column_name', 'unknown')] = drift_share
        
        logger.info(f"Drift detection completed. Drifted columns: {drift_results['drifted_columns']}")
        return drift_results
    
    def _detect_drift_statistical(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """Detect drift using statistical tests."""
        from scipy import stats
        
        drift_results = {
            'drift_detected': False,
            'drifted_columns': [],
            'drift_scores': {},
            'p_values': {},
            'timestamp': datetime.now().isoformat()
        }
        
        for col in self.feature_columns:
            if col not in current_data.columns or col not in self.reference_data.columns:
                continue
            
            # Kolmogorov-Smirnov test
            ref_data = self.reference_data[col].dropna()
            curr_data = current_data[col].dropna()
            
            if len(ref_data) > 0 and len(curr_data) > 0:
                ks_stat, p_value = stats.ks_2samp(ref_data, curr_data)
                
                drift_results['drift_scores'][col] = ks_stat
                drift_results['p_values'][col] = p_value
                
                if p_value < 0.05:  # Significant at 95% confidence
                    drift_results['drift_detected'] = True
                    drift_results['drifted_columns'].append(col)
        
        logger.info(f"Statistical drift detection completed. Drifted: {drift_results['drifted_columns']}")
        return drift_results
    
    def compute_psi(
        self,
        current_data: pd.DataFrame,
        n_bins: int = 10
    ) -> Dict[str, float]:
        """Compute Population Stability Index for each feature."""
        psi_scores = {}
        
        for col in self.feature_columns:
            if col not in current_data.columns or col not in self.reference_data.columns:
                continue
            
            # Create bins
            ref_data = self.reference_data[col].dropna()
            curr_data = current_data[col].dropna()
            
            if len(ref_data) < 2 or len(curr_data) < 2:
                continue
            
            # Calculate bin edges from reference data
            bins = np.linspace(ref_data.min(), ref_data.max(), n_bins + 1)
            
            # Calculate proportions
            ref_props = np.histogram(ref_data, bins=bins)[0] / len(ref_data)
            curr_props = np.histogram(curr_data, bins=bins)[0] / len(curr_data)
            
            # Avoid division by zero
            ref_props = np.where(ref_props == 0, 0.0001, ref_props)
            curr_props = np.where(curr_props == 0, 0.0001, curr_props)
            
            # Calculate PSI
            psi = np.sum((curr_props - ref_props) * np.log(curr_props / ref_props))
            psi_scores[col] = psi
        
        logger.info(f"PSI scores computed: {psi_scores}")
        return psi_scores


class PredictionDriftDetector:
    """Detect drift in model predictions."""
    
    def __init__(
        self,
        confidence_threshold: float = 0.5,
        window_size: int = 1000
    ):
        self.confidence_threshold = confidence_threshold
        self.window_size = window_size
        self._prediction_buffer = []
        self._confidence_buffer = []
    
    def add_predictions(
        self,
        predictions: np.ndarray,
        confidences: np.ndarray
    ) -> None:
        """Add new predictions to buffer."""
        for pred, conf in zip(predictions, confidences):
            self._prediction_buffer.append(pred)
            self._confidence_buffer.append(conf)
        
        # Maintain window size
        if len(self._prediction_buffer) > self.window_size:
            self._prediction_buffer = self._prediction_buffer[-self.window_size:]
            self._confidence_buffer = self._confidence_buffer[-self.window_size:]
    
    def detect_confidence_drift(self) -> Dict[str, Any]:
        """Detect drift in prediction confidence."""
        if len(self._confidence_buffer) < 100:
            return {'drift_detected': False, 'reason': 'Insufficient data'}
        
        confidences = np.array(self._confidence_buffer)
        recent_conf = confidences[-100:]
        historical_conf = confidences[:-100]
        
        mean_drift = abs(recent_conf.mean() - historical_conf.mean())
        std_drift = abs(recent_conf.std() - historical_conf.std())
        
        drift_detected = mean_drift > 0.1 or std_drift > 0.15
        
        return {
            'drift_detected': drift_detected,
            'mean_confidence_recent': float(recent_conf.mean()),
            'mean_confidence_historical': float(historical_conf.mean()),
            'std_confidence_recent': float(recent_conf.std()),
            'std_confidence_historical': float(historical_conf.std()),
            'timestamp': datetime.now().isoformat()
        }
    
    def detect_class_imbalance_drift(self) -> Dict[str, Any]:
        """Detect drift in class distribution."""
        if len(self._prediction_buffer) < 100:
            return {'drift_detected': False, 'reason': 'Insufficient data'}
        
        predictions = np.array(self._prediction_buffer)
        recent_preds = predictions[-100:]
        historical_preds = predictions[:-100]
        
        recent_ratio = recent_preds.mean()
        historical_ratio = historical_preds.mean()
        
        drift_detected = abs(recent_ratio - historical_ratio) > 0.1
        
        return {
            'drift_detected': drift_detected,
            'positive_ratio_recent': float(recent_ratio),
            'positive_ratio_historical': float(historical_ratio),
            'timestamp': datetime.now().isoformat()
        }


class DataQualityMonitor:
    """Monitor data quality metrics."""
    
    def __init__(self):
        self._quality_history = []
    
    def check_quality(
        self,
        data: pd.DataFrame,
        schema: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """Check data quality."""
        quality_report = {
            'timestamp': datetime.now().isoformat(),
            'row_count': len(data),
            'column_count': len(data.columns),
            'missing_values': {},
            'duplicate_rows': 0,
            'outliers': {},
            'quality_score': 100.0
        }
        
        # Missing values
        for col in data.columns:
            missing_count = data[col].isnull().sum()
            missing_pct = (missing_count / len(data)) * 100
            quality_report['missing_values'][col] = {
                'count': int(missing_count),
                'percentage': float(missing_pct)
            }
            
            # Deduct from quality score
            if missing_pct > 0:
                quality_report['quality_score'] -= min(missing_pct, 10)
        
        # Duplicate rows
        duplicates = data.duplicated().sum()
        quality_report['duplicate_rows'] = int(duplicates)
        if duplicates > 0:
            dup_pct = (duplicates / len(data)) * 100
            quality_report['quality_score'] -= min(dup_pct, 5)
        
        # Outliers (for numerical columns)
        for col in data.select_dtypes(include=[np.number]).columns:
            q1 = data[col].quantile(0.25)
            q3 = data[col].quantile(0.75)
            iqr = q3 - q1
            
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            
            outliers = ((data[col] < lower) | (data[col] > upper)).sum()
            outlier_pct = (outliers / len(data)) * 100
            
            quality_report['outliers'][col] = {
                'count': int(outliers),
                'percentage': float(outlier_pct)
            }
        
        quality_report['quality_score'] = max(0, quality_report['quality_score'])
        
        self._quality_history.append(quality_report)
        
        logger.info(f"Quality check completed. Score: {quality_report['quality_score']:.2f}")
        return quality_report
    
    def get_quality_trend(self) -> pd.DataFrame:
        """Get quality trend over time."""
        return pd.DataFrame(self._quality_history)
    
    def run_tests(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Run Evidently test suite."""
        column_mapping = ColumnMapping()
        
        test_suite = TestSuite(tests=[
            TestColumnsType(),
            TestNumberOfDriftedColumns(),
            TestNumberOfDuplicatedColumns(),
            TestNumberOfMissingValues(),
            TestShareOfMissingValues(),
        ])
        
        test_suite.run(
            reference_data=None,
            current_data=data,
            column_mapping=column_mapping
        )
        
        results = test_suite.as_dict()
        logger.info("Test suite completed")
        return results


class MonitoringDashboard:
    """Generate monitoring dashboard data."""
    
    def __init__(
        self,
        drift_detector: DriftDetector,
        quality_monitor: DataQualityMonitor
    ):
        self.drift_detector = drift_detector
        self.quality_monitor = quality_monitor
    
    def generate_dashboard_data(
        self,
        current_data: pd.DataFrame
    ) -> Dict[str, Any]:
        """Generate all dashboard data."""
        dashboard = {
            'generated_at': datetime.now().isoformat(),
            'data_summary': {
                'total_records': len(current_data),
                'total_features': len(current_data.columns),
                'date_range': {
                    'min': str(current_data.min()),
                    'max': str(current_data.max())
                } if 'timestamp' in current_data.columns else None
            },
            'drift_status': self.drift_detector.detect_drift(current_data),
            'quality_status': self.quality_monitor.check_quality(current_data),
            'quality_trend': self.quality_monitor.get_quality_trend().to_dict()
        }
        
        return dashboard
    
    def save_report(
        self,
        current_data: pd.DataFrame,
        output_path: str
    ) -> None:
        """Save monitoring report to file."""
        dashboard = self.generate_dashboard_data(current_data)
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(dashboard, f, indent=2, default=str)
        
        logger.info(f"Monitoring report saved to {output_path}")


def create_drift_detector(
    reference_data_path: Optional[str] = None,
    feature_columns: Optional[List[str]] = None
) -> DriftDetector:
    """Factory function to create drift detector."""
    if reference_data_path:
        return DriftDetector.load_reference_data(reference_data_path)
    return DriftDetector(feature_columns=feature_columns)
