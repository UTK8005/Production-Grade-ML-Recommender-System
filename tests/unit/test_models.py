"""Unit tests for classification models."""
import pytest
import numpy as np
import torch
import tempfile
from pathlib import Path

from src.models.classifier import (
    RecommendationDataset,
    RecommendationNN,
    PyTorchClassifier,
    EnsembleClassifier,
    ModelEvaluator,
    create_default_classifier
)


class TestRecommendationDataset:
    """Test PyTorch dataset."""
    
    def test_dataset_creation(self):
        """Test dataset creation with features and labels."""
        features = np.random.randn(100, 50).astype(np.float32)
        labels = np.random.randint(0, 2, 100)
        
        dataset = RecommendationDataset(features, labels)
        
        assert len(dataset) == 100
        assert dataset.features.shape == (100, 50)
        assert dataset.labels.shape == (100,)
    
    def test_dataset_getitem(self):
        """Test dataset item retrieval."""
        features = np.random.randn(10, 20).astype(np.float32)
        labels = np.random.randint(0, 2, 10)
        
        dataset = RecommendationDataset(features, labels)
        feature, label = dataset[0]
        
        assert feature.shape == (20,)
        assert isinstance(label, torch.Tensor)
    
    def test_dataset_without_labels(self):
        """Test dataset without labels (inference mode)."""
        features = np.random.randn(10, 20).astype(np.float32)
        
        dataset = RecommendationDataset(features)
        feature = dataset[0]
        
        assert feature.shape == (20,)


class TestRecommendationNN:
    """Test neural network model."""
    
    def test_model_creation(self):
        """Test model creation."""
        model = RecommendationNN(input_dim=100, hidden_dims=[64, 32])
        
        # Check layers
        assert model is not None
        
        # Check forward pass
        x = torch.randn(4, 100)
        output = model(x)
        
        assert output.shape == (4, 2)  # Binary classification
    
    def test_model_predict_proba(self):
        """Test probability prediction."""
        model = RecommendationNN(input_dim=50, hidden_dims=[32])
        model.eval()
        
        x = torch.randn(2, 50)
        proba = model.predict_proba(x)
        
        assert proba.shape == (2, 2)
        assert torch.allclose(proba.sum(dim=1), torch.ones(2), atol=1e-6)
    
    def test_model_different_hidden_configs(self):
        """Test model with different hidden layer configurations."""
        configs = [
            [32],
            [64, 32],
            [128, 64, 32],
            [256, 128, 64, 32]
        ]
        
        for hidden_dims in configs:
            model = RecommendationNN(input_dim=100, hidden_dims=hidden_dims)
            x = torch.randn(4, 100)
            output = model(x)
            
            assert output.shape == (4, 2)


class TestPyTorchClassifier:
    """Test PyTorch classifier wrapper."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X = np.random.randn(200, 50).astype(np.float32)
        y = np.random.randint(0, 2, 200)
        return X, y
    
    def test_classifier_creation(self, sample_data):
        """Test classifier creation."""
        X, y = sample_data
        
        clf = PyTorchClassifier(
            input_dim=50,
            hidden_dims=[32, 16],
            epochs=5,
            batch_size=32
        )
        
        assert clf.input_dim == 50
        assert clf.hidden_dims == [32, 16]
    
    def test_classifier_fit(self, sample_data):
        """Test classifier training."""
        X, y = sample_data
        
        clf = PyTorchClassifier(
            input_dim=50,
            hidden_dims=[32],
            epochs=10,
            batch_size=32
        )
        
        clf.fit(X, y)
        
        assert clf.model is not None
        assert len(clf._training_history) == 10
    
    def test_classifier_fit_with_validation(self, sample_data):
        """Test training with validation data."""
        X, y = sample_data
        
        # Split data
        X_train, X_val = X[:150], X[150:]
        y_train, y_val = y[:150], y[150:]
        
        clf = PyTorchClassifier(
            input_dim=50,
            hidden_dims=[32],
            epochs=10,
            early_stopping_patience=3
        )
        
        clf.fit(X_train, y_train, X_val, y_val)
        
        # Check validation was tracked
        assert all('val_loss' in h for h in clf._training_history)
    
    def test_classifier_predict(self, sample_data):
        """Test prediction."""
        X, y = sample_data
        
        clf = PyTorchClassifier(
            input_dim=50,
            hidden_dims=[32],
            epochs=5
        )
        clf.fit(X, y)
        
        predictions = clf.predict(X[:10])
        
        assert len(predictions) == 10
        assert all(p in [0, 1] for p in predictions)
    
    def test_classifier_predict_proba(self, sample_data):
        """Test probability prediction."""
        X, y = sample_data
        
        clf = PyTorchClassifier(
            input_dim=50,
            hidden_dims=[32],
            epochs=5
        )
        clf.fit(X, y)
        
        proba = clf.predict_proba(X[:10])
        
        assert proba.shape == (10, 2)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    
    def test_classifier_save_load(self, sample_data):
        """Test model save and load."""
        X, y = sample_data
        
        clf = PyTorchClassifier(
            input_dim=50,
            hidden_dims=[32],
            epochs=5
        )
        clf.fit(X, y)
        
        # Get predictions before save
        pred_before = clf.predict(X[:5])
        
        # Save model
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.pt"
            clf.save(str(model_path))
            
            # Load model
            clf_loaded = PyTorchClassifier(input_dim=50)
            clf_loaded.load(str(model_path))
            
            # Get predictions after load
            pred_after = clf_loaded.predict(X[:5])
            
            assert np.array_equal(pred_before, pred_after)
    
    def test_classifier_not_trained_error(self):
        """Test error when predicting without training."""
        clf = PyTorchClassifier(input_dim=50)
        X = np.random.randn(10, 50)
        
        with pytest.raises(RuntimeError):
            clf.predict(X)


class TestEnsembleClassifier:
    """Test ensemble classifier."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data."""
        np.random.seed(42)
        X = np.random.randn(100, 20)
        y = np.random.randint(0, 2, 100)
        return X, y
    
    def test_ensemble_creation(self):
        """Test ensemble creation."""
        models = [
            ("model1", PyTorchClassifier(input_dim=20, epochs=1)),
            ("model2", PyTorchClassifier(input_dim=20, epochs=1))
        ]
        
        ensemble = EnsembleClassifier(models, voting='soft')
        
        assert len(ensemble.models) == 2
        assert ensemble.voting == 'soft'
    
    def test_ensemble_fit(self, sample_data):
        """Test ensemble training."""
        X, y = sample_data
        
        models = [
            ("clf1", PyTorchClassifier(input_dim=20, epochs=5)),
            ("clf2", PyTorchClassifier(input_dim=20, epochs=5))
        ]
        
        ensemble = EnsembleClassifier(models)
        ensemble.fit(X, y)
        
        # All models should be trained
        for _, clf in ensemble.models:
            assert clf.model is not None
    
    def test_ensemble_predict(self, sample_data):
        """Test ensemble prediction."""
        X, y = sample_data
        
        models = [
            ("clf1", PyTorchClassifier(input_dim=20, epochs=5)),
            ("clf2", PyTorchClassifier(input_dim=20, epochs=5))
        ]
        
        ensemble = EnsembleClassifier(models)
        ensemble.fit(X, y)
        
        predictions = ensemble.predict(X[:10])
        
        assert len(predictions) == 10
        assert all(p in [0, 1] for p in predictions)
    
    def test_ensemble_predict_proba(self, sample_data):
        """Test ensemble probability prediction."""
        X, y = sample_data
        
        models = [
            ("clf1", PyTorchClassifier(input_dim=20, epochs=5)),
            ("clf2", PyTorchClassifier(input_dim=20, epochs=5))
        ]
        
        ensemble = EnsembleClassifier(models)
        ensemble.fit(X, y)
        
        proba = ensemble.predict_proba(X[:10])
        
        assert proba.shape == (10, 2)


class TestModelEvaluator:
    """Test model evaluation."""
    
    @pytest.fixture
    def sample_predictions(self):
        """Create sample predictions."""
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_pred = np.random.randint(0, 2, 100)
        y_proba = np.random.randn(100, 2)
        y_proba = np.exp(y_proba) / np.exp(y_proba).sum(axis=1, keepdims=True)
        return y_true, y_pred, y_proba
    
    def test_evaluate_basic_metrics(self, sample_predictions):
        """Test basic metric calculation."""
        y_true, y_pred, y_proba = sample_predictions
        
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(y_true, y_pred, y_proba)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
        
        # Metrics should be in valid ranges
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1'] <= 1
        assert 0 <= metrics['roc_auc'] <= 1
    
    def test_evaluate_without_proba(self, sample_predictions):
        """Test evaluation without probabilities."""
        y_true, y_pred, _ = sample_predictions
        
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(y_true, y_pred)
        
        assert 'accuracy' in metrics
        assert 'roc_auc' not in metrics
    
    def test_evaluate_threshold_metrics(self, sample_predictions):
        """Test threshold-based metrics."""
        y_true, y_pred, y_proba = sample_predictions
        
        evaluator = ModelEvaluator(thresholds=[0.3, 0.5, 0.7])
        metrics = evaluator.evaluate(y_true, y_pred, y_proba)
        
        assert 'precision_t0.3' in metrics
        assert 'recall_t0.3' in metrics
    
    def test_classification_report(self, sample_predictions):
        """Test classification report generation."""
        y_true, y_pred, _ = sample_predictions
        
        evaluator = ModelEvaluator()
        report = evaluator.classification_report(y_true, y_pred)
        
        assert isinstance(report, str)
        assert 'precision' in report
        assert 'recall' in report
        assert 'f1-score' in report


class TestCreateDefaultClassifier:
    """Test default classifier factory."""
    
    def test_create_default_classifier(self):
        """Test creating default classifier."""
        clf = create_default_classifier(input_dim=100)
        
        assert clf.input_dim == 100
        assert clf.hidden_dims == [256, 128, 64]
        assert clf.learning_rate == 0.001
        assert clf.batch_size == 256
        assert clf.epochs == 50
        assert clf.dropout_rate == 0.3
