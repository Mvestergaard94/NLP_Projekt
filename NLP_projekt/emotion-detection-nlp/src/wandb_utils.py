"""
wandb_utils.py
Weights & Biases integration utilities for experiment tracking.
"""

from typing import Any, Dict, Optional, List, Union
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Import wandb with error handling
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

try:
    from transformers import TrainingArguments
except ImportError:
    TrainingArguments = None


def initialize_wandb(
    config: Dict[str, Any],
    model_name: str,
    run_name: Optional[str] = None,
    tags: Optional[List[str]] = None
) -> Optional[Any]:
    """
    Initialize Weights & Biases run.
    
    Args:
        config: Configuration dictionary
        model_name: Name of the model being trained
        run_name: Custom run name (auto-generated if None)
        tags: Additional tags for this run
    
    Returns:
        W&B run object or None if disabled
    
    Example:
        >>> run = initialize_wandb(config, "bert-base-uncased")
        >>> # Training happens here
        >>> wandb.finish()
    """
    if not WANDB_AVAILABLE:
        print("⚠️ wandb not installed. Run: pip install wandb")
        return None
    
    # Get W&B config
    wandb_config = config.get('wandb', {}) if isinstance(config, dict) else config
    
    if not wandb_config.get('enabled', False):
        print("⚠️ W&B disabled in config. Set wandb.enabled=true to enable tracking.")
        return None
    
    # Create run name
    if run_name is None:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = wandb_config.get('run_name_prefix', 'run')
        run_name = f"{prefix}_{model_name}_{timestamp}"
    
    # Combine tags
    all_tags = wandb_config.get('tags', []).copy()
    if tags:
        all_tags.extend(tags)
    all_tags.append(model_name)
    
    # Initialize W&B
    run = wandb.init(
        project=wandb_config.get('project', 'emotion-detection'),
        entity=wandb_config.get('entity', None),
        name=run_name,
        tags=all_tags,
        config={
            'model_name': model_name,
            **config
        }
    )
    
    print(f"✅ W&B initialized: {run.name}")
    print(f"   Project: {wandb_config.get('project')}")
    print(f"   Entity: {wandb_config.get('entity')}")
    print(f"   URL: {run.url}")
    
    return run


def log_training_metrics(
    metrics: Dict[str, float],
    step: Optional[int] = None,
    prefix: str = ""
) -> None:
    """
    Log training metrics to W&B.
    
    Args:
        metrics: Dictionary of metric names and values
        step: Training step number
        prefix: Prefix for metric names (e.g., "train/", "eval/")
    
    Example:
        >>> log_training_metrics({"loss": 0.5, "accuracy": 0.85}, step=100, prefix="train/")
    """
    if not wandb.run:
        return
    
    # Add prefix to metric names
    prefixed_metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
    
    wandb.log(prefixed_metrics, step=step)


def log_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix"
) -> None:
    """
    Log confusion matrix to W&B.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        title: Plot title
    
    Example:
        >>> log_confusion_matrix(y_true, y_pred, list(id2label.values()))
    """
    if not wandb.run:
        return
    
    # Create W&B confusion matrix
    wandb.log({
        title: wandb.plot.confusion_matrix(
            probs=None,
            y_true=y_true,
            preds=y_pred,
            class_names=class_names
        )
    })


def log_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str]
) -> None:
    """
    Log per-class metrics to W&B.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
    
    Example:
        >>> log_classification_report(y_true, y_pred, list(id2label.values()))
    """
    if not wandb.run:
        return
    
    from sklearn.metrics import precision_recall_fscore_support
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    # Create table
    data = []
    for i, class_name in enumerate(class_names):
        data.append([
            class_name,
            precision[i],
            recall[i],
            f1[i],
            int(support[i])
        ])
    
    table = wandb.Table(
        columns=["Class", "Precision", "Recall", "F1-Score", "Support"],
        data=data
    )
    
    wandb.log({"classification_report": table})


def log_model_artifact(
    model_path: str,
    model_name: str,
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Log model as W&B artifact for versioning.
    
    Args:
        model_path: Path to saved model directory
        model_name: Name for the artifact
        metadata: Additional metadata to store
    
    Example:
        >>> log_model_artifact("models/bert-base-final", "bert-base", {"accuracy": 0.85})
    """
    if not wandb.run:
        return
    
    artifact = wandb.Artifact(
        name=model_name,
        type="model",
        metadata=metadata or {}
    )
    
    artifact.add_dir(model_path)
    wandb.log_artifact(artifact)
    
    print(f"✅ Model artifact logged: {model_name}")


def log_dataset_artifact(
    dataset_name: str,
    dataset_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Log dataset as W&B artifact.
    
    Args:
        dataset_name: Name for the dataset artifact
        dataset_path: Path to dataset (if local)
        metadata: Dataset metadata
    
    Example:
        >>> log_dataset_artifact("emotion-detection", metadata={"size": 10000, "labels": 6})
    """
    if not wandb.run:
        return
    
    artifact = wandb.Artifact(
        name=dataset_name,
        type="dataset",
        metadata=metadata or {}
    )
    
    if dataset_path:
        artifact.add_dir(dataset_path)
    
    wandb.log_artifact(artifact)
    print(f"✅ Dataset artifact logged: {dataset_name}")


def log_predictions_table(
    texts: List[str],
    true_labels: List[str],
    pred_labels: List[str],
    confidences: Optional[List[float]] = None,
    max_samples: int = 100
) -> None:
    """
    Log prediction examples as W&B table.
    
    Args:
        texts: Input texts
        true_labels: True emotion labels
        pred_labels: Predicted emotion labels
        confidences: Prediction confidences
        max_samples: Maximum samples to log
    
    Example:
        >>> log_predictions_table(texts[:100], true_labels[:100], pred_labels[:100])
    """
    if not wandb.run:
        return
    
    # Limit samples
    n = min(len(texts), max_samples)
    
    # Prepare data
    data = []
    for i in range(n):
        row = [
            texts[i],
            true_labels[i],
            pred_labels[i],
            "✅" if true_labels[i] == pred_labels[i] else "❌"
        ]
        if confidences:
            row.append(confidences[i])
        data.append(row)
    
    # Create table
    columns = ["Text", "True Label", "Predicted Label", "Correct"]
    if confidences:
        columns.append("Confidence")
    
    table = wandb.Table(columns=columns, data=data)
    wandb.log({"predictions": table})


def log_figure(figure: plt.Figure, name: str) -> None:
    """
    Log matplotlib figure to W&B.
    
    Args:
        figure: Matplotlib figure object
        name: Name for the logged figure
    
    Example:
        >>> fig, ax = plt.subplots()
        >>> ax.plot([1, 2, 3], [1, 4, 9])
        >>> log_figure(fig, "my_plot")
    """
    if not wandb.run:
        return
    
    wandb.log({name: wandb.Image(figure)})
    plt.close(figure)


def log_shap_explanation(
    shap_plot_path: str,
    name: str = "shap_explanation"
) -> None:
    """
    Log SHAP explanation plot to W&B.
    
    Args:
        shap_plot_path: Path to saved SHAP plot
        name: Name for the logged plot
    
    Example:
        >>> log_shap_explanation("results/shap_explanations/example_1.png")
    """
    if not wandb.run:
        return
    
    wandb.log({name: wandb.Image(shap_plot_path)})


def log_hyperparameters(training_args: TrainingArguments) -> None:
    """
    Log training hyperparameters to W&B config.
    
    Args:
        training_args: HuggingFace TrainingArguments
    
    Example:
        >>> log_hyperparameters(training_args)
    """
    if not wandb.run:
        return
    
    hyperparams = {
        'learning_rate': training_args.learning_rate,
        'batch_size': training_args.per_device_train_batch_size,
        'num_epochs': training_args.num_train_epochs,
        'weight_decay': training_args.weight_decay,
        'warmup_steps': training_args.warmup_steps,
        'max_grad_norm': training_args.max_grad_norm,
        'seed': training_args.seed,
        'fp16': training_args.fp16,
    }
    
    wandb.config.update(hyperparams)


def finish_wandb_run(final_metrics: Optional[Dict[str, float]] = None) -> None:
    """
    Finish W&B run and log final summary metrics.
    
    Args:
        final_metrics: Final metrics to log in summary
    
    Example:
        >>> finish_wandb_run({"final_accuracy": 0.87, "final_f1": 0.85})
    """
    if not wandb.run:
        return
    
    if final_metrics:
        for key, value in final_metrics.items():
            wandb.run.summary[key] = value
    
    print(f"\n✅ W&B run finished: {wandb.run.url}")
    wandb.finish()


class WandbCallback:
    """
    Custom callback for HuggingFace Trainer to log to W&B.
    
    Example:
        >>> from transformers import Trainer
        >>> callback = WandbCallback()
        >>> trainer = Trainer(..., callbacks=[callback])
    """
    
    def __init__(self, log_predictions: bool = True):
        """
        Initialize callback.
        
        Args:
            log_predictions: Whether to log prediction samples
        """
        self.log_predictions = log_predictions
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Called when logging metrics."""
        if wandb.run and logs:
            wandb.log(logs, step=state.global_step)
    
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Called after evaluation."""
        if wandb.run and metrics:
            # Log evaluation metrics
            eval_metrics = {f"eval/{k}": v for k, v in metrics.items()}
            wandb.log(eval_metrics, step=state.global_step)


# Context manager for W&B runs
class WandbContext:
    """
    Context manager for W&B runs.
    
    Example:
        >>> with WandbContext(config, "bert-base") as run:
        ...     # Training code here
        ...     wandb.log({"loss": 0.5})
    """
    
    def __init__(self, config: Dict[str, Any], model_name: str, **kwargs):
        """
        Initialize context.
        
        Args:
            config: Configuration dictionary
            model_name: Model name
            **kwargs: Additional arguments for initialize_wandb
        """
        self.config = config
        self.model_name = model_name
        self.kwargs = kwargs
        self.run = None
    
    def __enter__(self):
        """Enter context and initialize W&B."""
        self.run = initialize_wandb(self.config, self.model_name, **self.kwargs)
        return self.run
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context and finish W&B run."""
        if self.run:
            finish_wandb_run()
