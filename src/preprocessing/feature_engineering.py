"""Preprocessing module for feature engineering and transformation."""
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import pickle
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """Complete preprocessing pipeline for recommendation data."""
    
    def __init__(
        self,
        user_features: List[str],
        item_features: List[str],
        context_features: List[str],
        target_column: str = "conversion"
    ):
        self.user_features = user_features
        self.item_features = item_features
        self.context_features = context_features
        self.target_column = target_column
        
        # Initialize transformers
        self.scalers: Dict[str, StandardScaler] = {}
        self.encoders: Dict[str, LabelEncoder] = {}
        self.imputers: Dict[str, SimpleImputer] = {}
        self._is_fitted = False
    
    def fit(self, df: pd.DataFrame) -> 'PreprocessingPipeline':
        """Fit preprocessing pipeline on training data."""
        logger.info("Fitting preprocessing pipeline...")
        
        # Fit imputers
        for col in self.user_features + self.item_features + self.context_features:
            if col in df.columns:
                if df[col].dtype in ['float64', 'int64']:
                    self.imputers[col] = SimpleImputer(strategy='median')
                    self.imputers[col].fit(df[[col]])
                else:
                    self.imputers[col] = SimpleImputer(strategy='most_frequent')
                    self.imputers[col].fit(df[[col]])
        
        # Fit scalers for numerical features
        numerical_cols = df[self.user_features + self.item_features + self.context_features].select_dtypes(
            include=[np.number]
        ).columns
        
        for col in numerical_cols:
            if col in df.columns:
                self.scalers[col] = StandardScaler()
                self.scalers[col].fit(df[[col]])
        
        # Fit encoders for categorical features
        categorical_cols = df[self.user_features + self.item_features + self.context_features].select_dtypes(
            include=['object', 'category']
        ).columns
        
        for col in categorical_cols:
            if col in df.columns:
                self.encoders[col] = LabelEncoder()
                # Handle unseen categories
                df[col] = df[col].astype(str)
                self.encoders[col].fit(df[col])
        
        self._is_fitted = True
        logger.info("Preprocessing pipeline fitted successfully")
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted pipeline."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before transform")
        
        logger.info("Transforming data...")
        result = df.copy()
        
        # Apply imputers
        for col, imputer in self.imputers.items():
            if col in result.columns:
                result[[col]] = imputer.transform(result[[col]])
        
        # Apply scalers
        for col, scaler in self.scalers.items():
            if col in result.columns:
                result[f"{col}_scaled"] = scaler.transform(result[[col]])
        
        # Apply encoders
        for col, encoder in self.encoders.items():
            if col in result.columns:
                # Handle unseen categories
                result[col] = result[col].astype(str)
                known_classes = set(encoder.classes_)
                result[col] = result[col].apply(
                    lambda x: x if x in known_classes else encoder.classes_[0]
                )
                result[f"{col}_encoded"] = encoder.transform(result[col])
        
        logger.info(f"Transformed {len(result.columns)} features")
        return result
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)
    
    def save(self, path: str) -> None:
        """Save preprocessing pipeline to disk."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'wb') as f:
            pickle.dump({
                'scalers': self.scalers,
                'encoders': self.encoders,
                'imputers': self.imputers,
                'user_features': self.user_features,
                'item_features': self.item_features,
                'context_features': self.context_features,
                'target_column': self.target_column,
                '_is_fitted': self._is_fitted
            }, f)
        
        logger.info(f"Preprocessing pipeline saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'PreprocessingPipeline':
        """Load preprocessing pipeline from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        pipeline = cls(
            user_features=data['user_features'],
            item_features=data['item_features'],
            context_features=data['context_features'],
            target_column=data['target_column']
        )
        pipeline.scalers = data['scalers']
        pipeline.encoders = data['encoders']
        pipeline.imputers = data['imputers']
        pipeline._is_fitted = data['_is_fitted']
        
        logger.info(f"Preprocessing pipeline loaded from {path}")
        return pipeline


class InteractionFeatures:
    """Generate user-item interaction features."""
    
    def __init__(
        self,
        interaction_types: List[str] = None,
        time_decay_factor: float = 0.1
    ):
        self.interaction_types = interaction_types or ['click', 'view', 'purchase', 'cart']
        self.time_decay_factor = time_decay_factor
    
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate interaction features."""
        logger.info("Generating interaction features...")
        result = df.copy()
        
        # User-item interaction count
        if 'user_id' in result.columns and 'item_id' in result.columns:
            interaction_counts = result.groupby(['user_id', 'item_id']).size().reset_index(name='interaction_count')
            result = result.merge(interaction_counts, on=['user_id', 'item_id'], how='left')
        
        # User interaction history
        if 'user_id' in result.columns:
            user_stats = result.groupby('user_id').agg({
                'item_id': 'count',
                'event_type': lambda x: (x == 'purchase').sum()
            }).reset_index()
            user_stats.columns = ['user_id', 'user_total_interactions', 'user_purchases']
            result = result.merge(user_stats, on='user_id', how='left')
        
        # Item popularity
        if 'item_id' in result.columns:
            item_stats = result.groupby('item_id').agg({
                'user_id': 'count',
                'event_type': lambda x: (x == 'purchase').sum()
            }).reset_index()
            item_stats.columns = ['item_id', 'item_popularity', 'item_conversions']
            result = result.merge(item_stats, on='item_id', how='left')
        
        # Time decay weight
        if 'timestamp' in result.columns:
            result['timestamp'] = pd.to_datetime(result['timestamp'])
            max_time = result['timestamp'].max()
            result['time_diff'] = (max_time - result['timestamp']).dt.total_seconds() / 3600  # hours
            result['decay_weight'] = np.exp(-self.time_decay_factor * result['time_diff'])
        
        logger.info(f"Generated {len(result.columns)} features with interactions")
        return result


class SequenceFeatures:
    """Generate sequence-based features for user behavior."""
    
    def __init__(
        self,
        max_sequence_length: int = 50,
        embedding_dim: int = 64
    ):
        self.max_sequence_length = max_sequence_length
        self.embedding_dim = embedding_dim
    
    def generate_user_sequences(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """Generate user interaction sequences."""
        logger.info("Generating user sequences...")
        
        if 'user_id' not in df.columns or 'item_id' not in df.columns:
            return {}
        
        df = df.copy()
        if 'timestamp' in df.columns:
            df = df.sort_values(['user_id', 'timestamp'])
        
        sequences = df.groupby('user_id')['item_id'].apply(
            lambda x: x.tail(self.max_sequence_length).tolist()
        ).to_dict()
        
        logger.info(f"Generated sequences for {len(sequences)} users")
        return sequences
    
    def generate_sequence_features(self, sequence: List[str]) -> Dict[str, Any]:
        """Generate features from a sequence."""
        if not sequence:
            return {
                'sequence_length': 0,
                'unique_items': 0,
                'repetition_rate': 0
            }
        
        return {
            'sequence_length': len(sequence),
            'unique_items': len(set(sequence)),
            'repetition_rate': 1 - len(set(sequence)) / len(sequence),
            'last_item': sequence[-1] if sequence else None
        }


class AggregationFeatures:
    """Generate aggregated statistical features."""
    
    def __init__(self, aggregations: List[str] = None):
        self.aggregations = aggregations or ['mean', 'sum', 'count', 'min', 'max', 'std']
    
    def generate(
        self,
        df: pd.DataFrame,
        group_by: List[str],
        agg_columns: List[str]
    ) -> pd.DataFrame:
        """Generate aggregated features."""
        logger.info(f"Generating aggregated features for {group_by}...")
        
        agg_dict = {}
        for col in agg_columns:
            if col in df.columns:
                agg_dict[col] = self.aggregations
        
        if not agg_dict:
            logger.warning("No columns available for aggregation")
            return df
        
        aggregated = df.groupby(group_by).agg(agg_dict).reset_index()
        
        # Flatten column names
        aggregated.columns = ['_'.join(col).strip() if col[0] != group_by[0] else col[0] 
                             for col in aggregated.columns]
        
        logger.info(f"Generated {len(aggregated.columns)} aggregated features")
        return aggregated


def create_preprocessing_config() -> Dict[str, Any]:
    """Create default preprocessing configuration."""
    return {
        'user_features': [
            'user_id', 'age', 'gender', 'location', 'signup_date',
            'total_purchases', 'avg_order_value', 'days_since_last_purchase'
        ],
        'item_features': [
            'item_id', 'category', 'subcategory', 'brand', 'price',
            'rating', 'review_count', 'stock_status'
        ],
        'context_features': [
            'timestamp', 'device_type', 'browser', 'referrer',
            'session_duration', 'page_depth', 'hour', 'day_of_week'
        ],
        'target_column': 'conversion',
        'sequence_length': 50,
        'embedding_dim': 64
    }
