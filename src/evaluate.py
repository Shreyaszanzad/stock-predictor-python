"""
Evaluation and metrics module
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)
from typing import Optional
import os


def calculate_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """
    Calculate classification metrics
    
    Args:
        y_true: True target values
        y_pred: Predicted values
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    # Try to calculate ROC AUC if we have probabilities
    try:
        if hasattr(y_pred, 'values') and len(np.unique(y_pred)) > 1:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred)
    except:
        pass
    
    return metrics


def print_metrics(y_true: pd.Series, y_pred: pd.Series):
    """
    Print classification metrics
    
    Args:
        y_true: True target values
        y_pred: Predicted values
    """
    metrics = calculate_metrics(y_true, y_pred)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION METRICS")
    print("="*50)
    for metric, value in metrics.items():
        print(f"{metric.upper()}: {value:.4f}")
    print("="*50 + "\n")
    
    # Print classification report
    print("Classification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))
    
    # Print confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    print(f"\nTrue Negatives: {cm[0,0]}, False Positives: {cm[0,1]}")
    print(f"False Negatives: {cm[1,0]}, True Positives: {cm[1,1]}")


def plot_predictions(
    predictions: pd.DataFrame,
    save_path: Optional[str] = None,
    title: str = "Predictions vs Actual"
):
    """
    Plot predictions vs actual targets
    
    Args:
        predictions: DataFrame with 'Target' and 'Predictions' columns
        save_path: Path to save the plot (optional)
        title: Plot title
    
    Returns:
        matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(predictions.index, predictions["Target"], label="Actual", alpha=0.7)
    ax.plot(predictions.index, predictions["Predictions"], label="Predictions", alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Target")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
        plt.close(fig)
    else:
        # Return figure for Streamlit (don't show)
        pass
    
    return fig


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: pd.Series,
    save_path: Optional[str] = None,
    title: str = "Confusion Matrix"
):
    """
    Plot confusion matrix
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        save_path: Path to save the plot (optional)
        title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def plot_roc_curve(
    y_true: pd.Series,
    y_proba: pd.Series,
    save_path: Optional[str] = None,
    title: str = "ROC Curve"
):
    """
    Plot ROC curve
    
    Args:
        y_true: True target values
        y_proba: Predicted probabilities
        save_path: Path to save the plot (optional)
        title: Plot title
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    auc_score = roc_auc_score(y_true, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    
    plt.show()


def evaluate_backtest(
    predictions: pd.DataFrame,
    save_plots: bool = False,
    output_dir: str = "logs"
) -> dict:
    """
    Comprehensive evaluation of backtest results
    
    Args:
        predictions: DataFrame with 'Target' and 'Predictions' columns
        save_plots: Whether to save plots
        output_dir: Directory to save plots
    
    Returns:
        Dictionary of metrics
    """
    if predictions.empty:
        print("No predictions to evaluate")
        return {}
    
    # Calculate metrics
    metrics = calculate_metrics(predictions["Target"], predictions["Predictions"])
    
    # Print metrics
    print_metrics(predictions["Target"], predictions["Predictions"])
    
    # Print prediction distribution
    print("\nPrediction Distribution:")
    print(predictions["Predictions"].value_counts())
    print("\nTarget Distribution:")
    print(predictions["Target"].value_counts())
    print(f"\nTarget Distribution (%):")
    print(predictions["Target"].value_counts() / predictions.shape[0])
    
    # Plot predictions
    if save_plots:
        plot_path = os.path.join(output_dir, "predictions_plot.png")
        plot_predictions(predictions, save_path=plot_path)
        
        cm_path = os.path.join(output_dir, "confusion_matrix.png")
        plot_confusion_matrix(
            predictions["Target"],
            predictions["Predictions"],
            save_path=cm_path
        )
    
    return metrics
