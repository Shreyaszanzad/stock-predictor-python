"""
Model training and saving module
"""
import pandas as pd
import numpy as np
import joblib
import os
from typing import List, Optional, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


def train_model(
    train_data: pd.DataFrame,
    predictors: List[str],
    model_type: str = "random_forest",
    n_estimators: int = 200,
    min_samples_split: int = 50,
    random_state: int = 1,
    **kwargs
) -> RandomForestClassifier:
    """
    Train a machine learning model
    
    Args:
        train_data: Training DataFrame with features and Target
        predictors: List of predictor column names
        model_type: Type of model (currently only 'random_forest')
        n_estimators: Number of trees in random forest
        min_samples_split: Minimum samples required to split a node
        random_state: Random seed for reproducibility
        **kwargs: Additional model parameters
    
    Returns:
        Trained model
    """
    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1,
            **kwargs
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Train the model
    model.fit(train_data[predictors], train_data["Target"])
    
    return model


def predict(
    model,
    test_data: pd.DataFrame,
    predictors: List[str],
    use_proba: bool = False,
    threshold: float = 0.6
) -> pd.Series:
    """
    Make predictions on test data
    
    Args:
        model: Trained model
        test_data: Test DataFrame with features
        predictors: List of predictor column names
        use_proba: Whether to use probability threshold (default: False)
        threshold: Probability threshold if use_proba=True
    
    Returns:
        Series of predictions
    """
    if use_proba:
        preds = model.predict_proba(test_data[predictors])[:, 1]
        preds = (preds >= threshold).astype(int)
    else:
        preds = model.predict(test_data[predictors])
    
    preds = pd.Series(preds, index=test_data.index, name="Predictions")
    return preds


def backtest(
    data: pd.DataFrame,
    model,
    predictors: List[str],
    start: int = 2500,
    step: int = 250,
    use_proba: bool = False,
    threshold: float = 0.6
) -> pd.DataFrame:
    """
    Backtest model on historical data
    
    Args:
        data: Full DataFrame with features and Target
        model: Model class (not fitted) to use for backtesting
        predictors: List of predictor column names
        start: Starting index for backtesting
        step: Step size for each backtest window
        use_proba: Whether to use probability threshold
        threshold: Probability threshold if use_proba=True
    
    Returns:
        DataFrame with Target and Predictions
    """
    all_predictions = []
    
    for i in range(start, data.shape[0], step):
        train = data.iloc[0:i].copy()
        test = data.iloc[i:(i + step)].copy()
        
        if test.empty:
            continue
        
        # Train model on current training set
        current_model = train_model(
            train,
            predictors,
            n_estimators=model.n_estimators if hasattr(model, 'n_estimators') else 200,
            min_samples_split=model.min_samples_split if hasattr(model, 'min_samples_split') else 50,
            random_state=model.random_state if hasattr(model, 'random_state') else 1
        )
        
        # Make predictions
        predictions = predict(current_model, test, predictors, use_proba, threshold)
        
        # Combine with actual targets
        combined = pd.concat([test["Target"], predictions], axis=1)
        all_predictions.append(combined)
    
    if not all_predictions:
        return pd.DataFrame()
    
    return pd.concat(all_predictions)


def save_model(model, file_path: str):
    """
    Save trained model to file
    
    Args:
        model: Trained model
        file_path: Path to save the model
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(model, file_path)
    print(f"Model saved to {file_path}")


def load_model(file_path: str):
    """
    Load trained model from file
    
    Args:
        file_path: Path to the model file
    
    Returns:
        Loaded model
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Model file not found: {file_path}")
    
    model = joblib.load(file_path)
    print(f"Model loaded from {file_path}")
    return model


def train_test_split_data(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets
    
    Args:
        data: Full DataFrame
        test_size: Proportion of data to use for testing
        random_state: Random seed
    
    Returns:
        Tuple of (train_data, test_data)
    """
    # For time series, we typically use the last portion as test set
    split_idx = int(len(data) * (1 - test_size))
    train_data = data.iloc[:split_idx].copy()
    test_data = data.iloc[split_idx:].copy()
    
    return train_data, test_data
