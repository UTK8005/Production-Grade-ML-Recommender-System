"""Model experimentation framework with MLflow integration."""
import logging
from typing import Dict, Any, Optional, List, Callable
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import json
import pickle

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.config import settings
from src.models.classifier import PyTorchClassifier, ModelEvaluator

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """Track and manage ML experiments with MLflow."""
    
    def __init__(
        self,
        experiment_name: Optional[str] = None,
        tracking_uri: Optional[str] = None
    ):
        self.experiment_name = experiment_name or settings.mlflow_experiment_name
        self.tracking_uri = tracking_uri or settings.mlflow_tracking_uri
        
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        
        logger.info(f"Experiment tracker initialized: {self.experiment_name}")
    
    @contextmanager
    def run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        description: Optional[str] = None
    ):
        """Context manager for MLflow run."""
        run_name = run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        with mlflow.start_run(run_name=run_name) as run:
            if tags:
                for key, value in tags.items():
                    mlflow.set_tag(key, value)
            
            if description:
                mlflow.set_tag("description", description)
            
            logger.info(f"Started MLflow run: {run.info.run_id}")
            yield run.info.run_id
            
            logger.info(f"Completed MLflow run: {run.info.run_id}")
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """Log parameters."""
        for key, value in params.items():
            mlflow.log_param(key, value)
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log metrics."""
        for key, value in metrics.items():
            if step is not None:
                mlflow.log_metric(key, value, step=step)
            else:
                mlflow.log_metric(key, value)
    
    def log_model(
        self,
        model: PyTorchClassifier,
        artifact_path: str = "model",
        registered_model_name: Optional[str] = None
    ) -> None:
        """Log model artifact."""
        if model.model is not None:
            mlflow.pytorch.log_model(
                model.model,
                artifact_path=artifact_path,
                registered_model_name=registered_model_name
            )
    
    def log_artifact(self, path: str, artifact_path: Optional[str] = None) -> None:
        """Log file artifact."""
        mlflow.log_artifact(path, artifact_path)
    
    def log_figure(self, figure, path: str) -> None:
        """Log matplotlib figure."""
        mlflow.log_figure(figure, path)
    
    def get_run(self, run_id: str) -> Any:
        """Get run details."""
        return mlflow.get_run(run_id)
    
    def search_runs(
        self,
        filter_string: Optional[str] = None,
        order_by: Optional[List[str]] = None,
        max_results: int = 100
    ) -> List[Any]:
        """Search runs."""
        return mlflow.search_runs(
            experiment_names=[self.experiment_name],
            filter_string=filter_string,
            order_by=order_by,
            max_results=max_results
        )
    
    def compare_runs(self, run_ids: List[str]) -> pd.DataFrame:
        """Compare multiple runs."""
        runs = []
        for run_id in run_ids:
            run = self.get_run(run_id)
            runs.append({
                'run_id': run_id,
                'metrics': run.data.metrics,
                'params': run.data.params,
                'tags': run.data.tags
            })
        return pd.DataFrame(runs)


class HyperparameterTuner:
    """Hyperparameter tuning with experiment tracking."""
    
    def __init__(
        self,
        experiment_tracker: ExperimentTracker,
        param_grid: Dict[str, List[Any]],
        scoring_metric: str = "f1",
        n_jobs: int = 1
    ):
        self.experiment_tracker = experiment_tracker
        self.param_grid = param_grid
        self.scoring_metric = scoring_metric
        self.n_jobs = n_jobs
        self._results = []
    
    def search(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        base_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Grid search for best hyperparameters."""
        logger.info("Starting hyperparameter search...")
        
        base_config = base_config or {}
        all_params = list(ParameterGrid(self.param_grid))
        
        logger.info(f"Testing {len(all_params)} parameter combinations")
        
        best_score = 0.0
        best_params = None
        best_model = None
        
        for i, params in enumerate(all_params):
            run_name = f"trial_{i + 1}_{len(all_params)}"
            logger.info(f"Running {run_name} with params: {params}")
            
            with self.experiment_tracker.run(
                run_name=run_name,
                tags={"type": "hpo", "trial": str(i + 1)}
            ):
                # Merge base config with trial params
                trial_config = {**base_config, **params}
                
                # Create and train model
                model = PyTorchClassifier(
                    input_dim=X_train.shape[1],
                    **trial_config
                )
                model.fit(X_train, y_train, X_val, y_val)
                
                # Evaluate
                evaluator = ModelEvaluator()
                y_pred = model.predict(X_val)
                y_proba = model.predict_proba(X_val)
                metrics = evaluator.evaluate(y_val, y_pred, y_proba)
                
                # Log everything
                self.experiment_tracker.log_params(trial_config)
                self.experiment_tracker.log_metrics(metrics)
                
                # Track results
                score = metrics.get(self.scoring_metric, 0)
                self._results.append({
                    'params': trial_config,
                    'metrics': metrics,
                    'score': score
                })
                
                if score > best_score:
                    best_score = score
                    best_params = trial_config
                    best_model = model
                    logger.info(f"New best score: {best_score:.4f}")
        
        logger.info(f"Hyperparameter search completed. Best {self.scoring_metric}: {best_score:.4f}")
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'best_model': best_model,
            'all_results': self._results
        }
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """Get search results as DataFrame."""
        results = []
        for r in self._results:
            row = {**r['params'], **r['metrics'], 'score': r['score']}
            results.append(row)
        return pd.DataFrame(results)
    
    def plot_results(self, x_param: str, y_param: str, metric: str = "f1"):
        """Plot hyperparameter search results."""
        import matplotlib.pyplot as plt
        
        df = self.get_results_dataframe()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(
            df[x_param], 
            df[y_param], 
            c=df[metric],
            cmap='viridis',
            s=100,
            alpha=0.6
        )
        plt.colorbar(scatter, label=metric)
        ax.set_xlabel(x_param)
        ax.set_ylabel(y_param)
        ax.set_title(f'Hyperparameter Search Results ({metric})')
        
        return fig


class ModelRegistry:
    """Model versioning and registry management."""
    
    def __init__(
        self,
        experiment_tracker: ExperimentTracker,
        model_name: str = "recommendation_classifier"
    ):
        self.experiment_tracker = experiment_tracker
        self.model_name = model_name
    
    def register_model(
        self,
        run_id: str,
        model_path: str = "model",
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Register model from a run."""
        logger.info(f"Registering model from run {run_id}")
        
        # Register with MLflow
        model_uri = f"runs:/{run_id}/{model_path}"
        
        try:
            registered_model = mlflow.register_model(model_uri, self.model_name)
            
            # Add metadata as tags
            if metadata:
                client = mlflow.tracking.MlflowClient()
                for key, value in metadata.items():
                    client.set_registered_model_tag(
                        self.model_name, 
                        key, 
                        str(value)
                    )
            
            logger.info(f"Model registered: {registered_model.version}")
            return registered_model.version
            
        except Exception as e:
            logger.error(f"Failed to register model: {e}")
            raise
    
    def get_latest_version(self, stage: str = "None") -> Optional[str]:
        """Get latest model version."""
        client = mlflow.tracking.MlflowClient()
        
        try:
            if stage == "None":
                # Get latest version regardless of stage
                versions = client.search_model_versions(
                    f"name='{self.model_name}'",
                    order_by=["version_number DESC"],
                    max_results=1
                )
                return versions[0].version if versions else None
            else:
                # Get latest version in specific stage
                versions = client.get_latest_versions(self.model_name, stages=[stage])
                return versions[0].version if versions else None
                
        except Exception as e:
            logger.error(f"Failed to get model version: {e}")
            return None
    
    def transition_version(
        self,
        version: str,
        stage: str,
        archive_existing: bool = True
    ) -> None:
        """Transition model version to stage."""
        client = mlflow.tracking.MlflowClient()
        
        if archive_existing:
            # Archive existing versions in this stage
            existing = client.get_latest_versions(self.model_name, stages=[stage])
            for v in existing:
                client.transition_model_version_stage(
                    name=self.model_name,
                    version=v.version,
                    stage="Archived"
                )
        
        # Transition new version
        client.transition_model_version_stage(
            name=self.model_name,
            version=version,
            stage=stage
        )
        
        logger.info(f"Model version {version} transitioned to {stage}")
    
    def load_model(
        self,
        version: Optional[str] = None,
        stage: str = "Production"
    ) -> Any:
        """Load model from registry."""
        if version is None:
            version = self.get_latest_version(stage)
        
        if version is None:
            raise ValueError("No model version found")
        
        model_uri = f"models:/{self.model_name}/{version}"
        logger.info(f"Loading model: {model_uri}")
        
        return mlflow.pytorch.load_model(model_uri)


class ExperimentComparator:
    """Compare and analyze experiments."""
    
    def __init__(self, experiment_tracker: ExperimentTracker):
        self.experiment_tracker = experiment_tracker
    
    def compare_experiments(
        self,
        experiment_names: List[str],
        metric: str = "f1"
    ) -> pd.DataFrame:
        """Compare multiple experiments."""
        all_runs = []
        
        for exp_name in experiment_names:
            runs = mlflow.search_runs(
                experiment_names=[exp_name],
                order_by=[f"metrics.{metric} DESC"]
            )
            runs['experiment'] = exp_name
            all_runs.append(runs)
        
        return pd.concat(all_runs, ignore_index=True)
    
    def get_best_run(
        self,
        metric: str = "f1",
        filter_string: Optional[str] = None
    ) -> Optional[str]:
        """Get best run by metric."""
        runs = self.experiment_tracker.search_runs(
            filter_string=filter_string,
            order_by=[f"metrics.{metric} DESC"],
            max_results=1
        )
        
        if len(runs) > 0:
            return runs.iloc[0]['run_id']
        return None
    
    def generate_report(
        self,
        run_ids: Optional[List[str]] = None,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate experiment report."""
        if run_ids is None:
            runs_df = self.experiment_tracker.search_runs()
            run_ids = runs_df['run_id'].tolist()
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'total_runs': len(run_ids),
            'runs': []
        }
        
        for run_id in run_ids:
            run = self.experiment_tracker.get_run(run_id)
            report['runs'].append({
                'run_id': run_id,
                'name': run.info.run_name,
                'status': run.info.status,
                'metrics': run.data.metrics,
                'params': run.data.params,
                'tags': run.data.tags
            })
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
        
        return report


def create_experiment_tracker(
    experiment_name: Optional[str] = None
) -> ExperimentTracker:
    """Factory function to create experiment tracker."""
    return ExperimentTracker(experiment_name=experiment_name)
