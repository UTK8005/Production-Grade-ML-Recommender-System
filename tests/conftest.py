"""Shared pytest fixtures and configuration."""
import pytest
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path


@pytest.fixture(scope="session")
def sample_data():
    """Create sample dataset for testing."""
    np.random.seed(42)
    n_samples = 1000
    
    data = pd.DataFrame({
        'user_id': [f'user_{i}' for i in range(n_samples)],
        'item_id': [f'item_{i % 100}' for i in range(n_samples)],
        'timestamp': pd.date_range('2024-01-01', periods=n_samples, freq='H'),
        'event_type': np.random.choice(['click', 'view', 'purchase'], n_samples),
        'age': np.random.randint(18, 70, n_samples),
        'session_duration': np.random.exponential(300, n_samples),
        'click_count': np.random.poisson(5, n_samples),
        'device_type': np.random.choice(['mobile', 'desktop', 'tablet'], n_samples),
        'category': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
        'conversion': np.random.randint(0, 2, n_samples)
    })
    
    return data


@pytest.fixture(scope="session")
def temp_data_dir(sample_data):
    """Create temporary directory with sample data files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Save as different formats
        sample_data.to_parquet(tmpdir / "data.parquet", index=False)
        sample_data.to_csv(tmpdir / "data.csv", index=False)
        sample_data.to_json(tmpdir / "data.json", orient="records", lines=True)
        
        yield tmpdir


@pytest.fixture
def small_sample_data():
    """Create small sample dataset for quick tests."""
    np.random.seed(42)
    n_samples = 100
    
    return pd.DataFrame({
        'user_id': [f'user_{i}' for i in range(n_samples)],
        'item_id': [f'item_{i % 10}' for i in range(n_samples)],
        'timestamp': pd.date_range('2024-01-01', periods=n_samples, freq='H'),
        'event_type': np.random.choice(['click', 'view', 'purchase'], n_samples),
        'age': np.random.randint(18, 70, n_samples),
        'conversion': np.random.randint(0, 2, n_samples)
    })


@pytest.fixture
def classification_data():
    """Create data for classification tests."""
    np.random.seed(42)
    n_samples = 500
    
    # Create separable classes
    X_class0 = np.random.randn(n_samples // 2, 20) + np.array(range(20)) * 0.5
    X_class1 = np.random.randn(n_samples // 2, 20) - np.array(range(20)) * 0.5
    
    X = np.vstack([X_class0, X_class1])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    
    return X, y


@pytest.fixture
def mock_model_checkpoint():
    """Create mock model checkpoint file."""
    import torch
    
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        checkpoint = {
            'model_state_dict': {},
            'input_dim': 100,
            'hidden_dims': [256, 128, 64],
            'training_history': []
        }
        torch.save(checkpoint, f.name)
        yield f.name
        Path(f.name).unlink()


@pytest.fixture(autouse=True)
def reset_random_state():
    """Reset random state before each test."""
    np.random.seed(42)
    yield


# Configure pytest markers
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "e2e: marks tests as end-to-end tests")
