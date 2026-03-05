"""Model training pipeline."""
import logging
from typing import Dict, Any, Optional
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import settings
from src.models.classifier import (
    PyTorchClassifier, EnsembleClassifier, 
    ModelEvaluator, create_default_classifier
)
from src.preprocessing.feature_engineering import PreprocessingPipeline

logger = logging.getLogger(__name__)


def train(
    data_path: str,
    model_output_path: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Main training function."""
    logger.info("Starting model training...")
    
    # Load data
    logger.info(f"Loading data from {data_path}")
    df = pd.read_parquet(data_path) if data_path.endswith('.parquet') else pd.read_csv(data_path)
    
    # Prepare features and target
    feature_cols = [col for col in df.columns if col not in ['target', 'conversion', 'label']]
    X = df[feature_cols].values
    y = df['conversion'].values if 'conversion' in df.columns else df['label'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create and train model
    input_dim = X_train.shape[1]
    model = create_default_classifier(input_dim)
    
    model.fit(X_train, y_train, X_val, y_val)
    
    # Evaluate
    evaluator = ModelEvaluator()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    metrics = evaluator.evaluate(y_test, y_pred, y_proba)
    
    # Save model
    output_path = model_output_path or settings.model_path
    model.save(f"{output_path}/model.pt")
    
    logger.info(f"Training completed. Metrics: {metrics}")
    
    return {
        'metrics': metrics,
        'model_path': f"{output_path}/model.pt",
        'training_samples': len(X_train),
        'test_samples': len(X_test)
    }


def main():
    """CLI entry point for training."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train recommendation model')
    parser.add_argument('--data', type=str, required=True, help='Path to training data')
    parser.add_argument('--output', type=str, default='data/models', help='Output path')
    parser.add_argument('--config', type=str, help='Path to config file')
    
    args = parser.parse_args()
    
    train(args.data, args.output)


if __name__ == '__main__':
    main()
