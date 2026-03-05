"""Classification models for recommendation system."""
import logging
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import pickle
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)

logger = logging.getLogger(__name__)


class RecommendationDataset(Dataset):
    """PyTorch Dataset for recommendation data."""
    
    def __init__(
        self,
        features: np.ndarray,
        labels: Optional[np.ndarray] = None
    ):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels) if labels is not None else None
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.labels is not None:
            return self.features[idx], self.labels[idx]
        return self.features[idx]


class RecommendationNN(nn.Module):
    """Neural Network for recommendation classification."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = None,
        dropout_rate: float = 0.3,
        embedding_dim: Optional[int] = None
    ):
        super().__init__()
        
        self.hidden_dims = hidden_dims or [256, 128, 64]
        self.dropout_rate = dropout_rate
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, 2)  # Binary classification
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.feature_extractor(x)
        x = self.classifier(x)
        return x
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get prediction probabilities."""
        logits = self.forward(x)
        return self.softmax(logits)


class PyTorchClassifier(BaseEstimator, ClassifierMixin):
    """PyTorch-based classifier wrapper with sklearn interface."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = None,
        learning_rate: float = 0.001,
        batch_size: int = 256,
        epochs: int = 50,
        dropout_rate: float = 0.3,
        early_stopping_patience: int = 10,
        device: Optional[str] = None
    ):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or [256, 128, 64]
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.dropout_rate = dropout_rate
        self.early_stopping_patience = early_stopping_patience
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model: Optional[RecommendationNN] = None
        self._training_history = []
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> 'PyTorchClassifier':
        """Train the model."""
        logger.info(f"Training PyTorch classifier on {self.device}")
        
        # Initialize model
        self.model = RecommendationNN(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            dropout_rate=self.dropout_rate
        ).to(self.device)
        
        # Create data loaders
        train_dataset = RecommendationDataset(X, y)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            num_workers=0
        )
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0.0
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            val_loss = 0.0
            if X_val is not None and y_val is not None:
                val_loss = self._evaluate_loss(X_val, y_val, criterion)
                scheduler.step(val_loss)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= self.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break
            
            self._training_history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss
            })
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch + 1}/{self.epochs}, "
                           f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        logger.info("Training completed")
        return self
    
    def _evaluate_loss(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        criterion: nn.Module
    ) -> float:
        """Evaluate model loss on validation data."""
        self.model.eval()
        val_dataset = RecommendationDataset(X, y)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        total_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if self.model is None:
            raise RuntimeError("Model must be trained before prediction")
        
        self.model.eval()
        dataset = RecommendationDataset(X)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        all_probs = []
        with torch.no_grad():
            for batch_x in loader:
                if isinstance(batch_x, tuple):
                    batch_x = batch_x[0]
                batch_x = batch_x.to(self.device)
                probs = self.model.predict_proba(batch_x)
                all_probs.append(probs.cpu().numpy())
        
        return np.vstack(all_probs)
    
    def get_training_history(self) -> List[Dict[str, Any]]:
        """Get training history."""
        return self._training_history
    
    def save(self, path: str) -> None:
        """Save model to disk."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'learning_rate': self.learning_rate,
            'dropout_rate': self.dropout_rate,
            'training_history': self._training_history
        }, save_path)
        
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str) -> 'PyTorchClassifier':
        """Load model from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.input_dim = checkpoint['input_dim']
        self.hidden_dims = checkpoint['hidden_dims']
        self.dropout_rate = checkpoint['dropout_rate']
        self._training_history = checkpoint['training_history']
        
        self.model = RecommendationNN(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            dropout_rate=self.dropout_rate
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        logger.info(f"Model loaded from {path}")
        return self


class EnsembleClassifier(BaseEstimator, ClassifierMixin):
    """Ensemble classifier combining multiple models."""
    
    def __init__(
        self,
        models: List[Tuple[str, BaseEstimator]],
        voting: str = 'soft'
    ):
        self.models = models
        self.voting = voting
        self._names = [name for name, _ in models]
        self._classifiers = [clf for _, clf in models]
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'EnsembleClassifier':
        """Fit all classifiers."""
        logger.info(f"Fitting {len(self.models)} classifiers...")
        
        for name, clf in self.models:
            logger.info(f"Training {name}...")
            clf.fit(X, y)
        
        logger.info("All classifiers trained")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using ensemble."""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get averaged prediction probabilities."""
        all_probs = []
        
        for name, clf in self.models:
            try:
                probs = clf.predict_proba(X)
                all_probs.append(probs)
            except Exception as e:
                logger.warning(f"{name} failed: {e}")
        
        if not all_probs:
            raise RuntimeError("All classifiers failed")
        
        # Average probabilities
        avg_probs = np.mean(all_probs, axis=0)
        return avg_probs
    
    def get_individual_predictions(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Get predictions from individual models."""
        predictions = {}
        
        for name, clf in self.models:
            try:
                predictions[name] = clf.predict(X)
            except Exception as e:
                logger.warning(f"{name} failed: {e}")
        
        return predictions


class ModelEvaluator:
    """Evaluate classification models."""
    
    def __init__(self, thresholds: Optional[List[float]] = None):
        self.thresholds = thresholds or [0.3, 0.5, 0.7]
    
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Comprehensive model evaluation."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0)
        }
        
        if y_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
            
            # Threshold-based metrics
            for threshold in self.thresholds:
                y_pred_thresh = (y_proba[:, 1] >= threshold).astype(int)
                metrics[f'precision_t{threshold}'] = precision_score(
                    y_true, y_pred_thresh, zero_division=0
                )
                metrics[f'recall_t{threshold}'] = recall_score(
                    y_true, y_pred_thresh, zero_division=0
                )
        
        logger.info(f"Evaluation metrics: {metrics}")
        return metrics
    
    def classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_names: Optional[List[str]] = None
    ) -> str:
        """Generate detailed classification report."""
        return classification_report(
            y_true, 
            y_pred, 
            target_names=target_names or ['No Conversion', 'Conversion']
        )


def create_default_classifier(input_dim: int) -> PyTorchClassifier:
    """Create a default classifier configuration."""
    return PyTorchClassifier(
        input_dim=input_dim,
        hidden_dims=[256, 128, 64],
        learning_rate=0.001,
        batch_size=256,
        epochs=50,
        dropout_rate=0.3,
        early_stopping_patience=10
    )
