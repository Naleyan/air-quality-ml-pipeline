"""
Model evaluation module for Air Quality ML Pipeline.

This module provides core evaluation functionality used by the package.
For detailed evaluation with visualizations, see utils.evaluation_utils.
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, KFold, GridSearchCV
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score, make_scorer, mean_squared_error

from sklearn.model_selection import KFold

# TODO Import GridSearchCV for hyperparameter optimization (Workshop 3) 
"""from sklearn.model_selection import GridSearchCV"""
# TODO Import MLflow (Workshop 4)
import mlflow


from utils.config import N_SPLITS, RANDOM_STATE
from utils.logger import get_logger, LogLevel


class Evaluator:
    """
    Core evaluator for air quality prediction models.
    
    This class handles basic model evaluation including cross-validation
    and metrics calculation used by the package components.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        pass
    
    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate comprehensive regression metrics.
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            
        Returns:
            Dictionary with calculated metrics
        """
        # TODO Calculate comprehensive regression metrics
        rmse = np.sqrt(root_mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Create metrics dictionary
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        
        return metrics
    
    def cross_validate_model(self, model, X, y, groups=None):
        """
        Perform cross-validation using GroupKFold.
        
        This method uses GroupKFold to ensure entire cities are either in training 
        OR validation, never both, preventing data leakage.
        
        Args:
            model: Scikit-learn model to evaluate
            X: Feature matrix
            y: Target variable
            groups: Grouping variable for GroupKFold (e.g., cities)
            
        Returns:
            Dictionary with cross-validation results
        """
        logger = get_logger()
        logger.info(f"Cross-validating {model.__class__.__name__}...", LogLevel.NORMAL)
        
        # TODO Set up GroupKFold cross-validation
        # If groups provided, use GroupKFold with N_SPLITS and RANDOM_STATE
        # Else if no groups provided, use KFold with N_SPLITS, shuffle=True and RANDOM_STATE
        if groups is not None:
            gkf = GroupKFold(n_splits=N_SPLITS)
            splits = gkf.split(X, y, groups)
            cv_strategy = 'GroupKFold'
        else:
            kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
            splits = kf.split(X, y)
            cv_strategy = 'KFold'
        
        fold_results = []
        # TODO Perform cross-validation enumerating folds
        for fold_num, (train_idx, val_idx) in enumerate(splits):
            # Split data
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            # Train model
            model.fit(X_train, y_train)
            # Predict
            y_pred = model.predict(X_val)
            
            # Calculate metrics and append to fold_results
            metrics = self.calculate_metrics(y_val, y_pred)
            fold_results.append(metrics)
            # Logging
            if logger.level >= LogLevel.NORMAL:
                print(f"  Fold {fold_num+1}: RMSE={metrics['rmse']:.3f}, MAE={metrics['mae']:.3f}, R²={metrics['r2']:.3f}")
                #logger.log_metrics(metrics)
                
        
        # Aggregate results
        cv_results = {}
        # Enumerate metrics and calculate mean/std across folds
        for metric in fold_results[0].keys():
            values = [fold[metric] for fold in fold_results]
            cv_results[f'{metric}_mean'] = np.mean(values)
            cv_results[f'{metric}_std'] = np.std(values)
        
            # Log cross-validation results (metrics only - must be numeric)
            # Add additional CV metadata (metrics only - must be numeric)
            # Log strategy as parameter (strings allowed in parameters)
        if mlflow.active_run():
            # Log numeric metrics only
            cv_metrics = {f'cv_{k}': v for k, v in cv_results.items()}  # Prefix metrics with 'cv_'
            mlflow.log_metrics(cv_metrics)
            
            # Log CV metadata as parameters
            mlflow.log_params({
                'cv_strategy': cv_strategy,# KFold ou GroupKFold
                'n_splits': N_SPLITS,
                'n_samples': X.shape[0],
                'n_features': X.shape[1]
            })
            
        # Logging
        if logger.level >= LogLevel.NORMAL:
            print(f"  Average: RMSE={cv_results['rmse_mean']:.3f}±{cv_results['rmse_std']:.3f}")
                
        return cv_results
    
    
    def hyperparameter_optimization_cv(self, model, param_grid, X, y, groups=None):
        """
        Perform hyperparameter optimization using GridSearchCV with geographic cross-validation.
        
        This method combines GridSearchCV with GroupKFold to ensure that entire cities
        are either in training OR validation during hyperparameter search, preventing data leakage.
        
        Args:
            model: Scikit-learn model to optimize
            param_grid: Dictionary of hyperparameters to search
            X: Feature matrix
            y: Target variable
            groups: Grouping variable for GroupKFold (e.g., cities)
            
        Returns:
            Tuple of (best_model, best_params, best_score)
        """
        logger = get_logger()
        logger.info(f"Optimizing hyperparameters for {model.__class__.__name__}...", LogLevel.NORMAL)
        

        # TODO Add hyperparameter optimization with geographic cross-validation (Workshop 3)

        # Set up cross-validation strategy
        # Configure GridSearchCV with geographic cross-validation
        # Fit GridSearchCV
        # Extract results (GridSearchCV returns negative RMSE, convert to positive)
        # Logging

        # RMSE scorer (sklearn returns negative RMSE by convention)
        rmse_scorer = make_scorer(
        lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
        greater_is_better=False
        )

        if groups is not None:
            logger.info("Using GroupKFold for geographic CV")
            cv_strategy = GroupKFold(n_splits=4)
        else:
            logger.info("Using KFold CV (no groups provided)")
            cv_strategy = KFold(n_splits=4, shuffle=True, random_state=42)

        # GridSearchCV
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring=rmse_scorer,
            cv=cv_strategy,
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X, y, groups=groups)

        # Récupération des meilleurs résultats 
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_score = -grid_search.best_score_  # car on veut un RMSE positif

        logger.info(f"Best RMSE: {best_score:.4f}")
        logger.info(f"Best parameters: {best_params}")

        logger.success(f"Best RMSE: {best_score:.3f}")
        if logger.level >= LogLevel.NORMAL:
            print(f"  Best parameters: {best_params}")
        
        return best_model, best_params, best_score

