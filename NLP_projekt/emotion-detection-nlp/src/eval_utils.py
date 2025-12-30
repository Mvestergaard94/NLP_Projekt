"""
eval_utils.py
Enhanced evaluation and visualization utilities.
"""

from typing import Any, Dict, List, Optional, Tuple
from transformers import pipeline, PreTrainedModel, PreTrainedTokenizer
from datasets import Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
    precision_recall_fscore_support
)
from pathlib import Path
import json


def get_pipeline(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    device: int = -1
) -> Any:
    """
    Create HuggingFace pipeline for text classification.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer
        device: Device to run on (-1 for CPU, 0+ for GPU)
    
    Returns:
        Text classification pipeline
    
    Example:
        >>> pipe = get_pipeline(model, tokenizer, device=0)
        >>> result = pipe("I am so happy!")
        >>> print(result)
    """
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        return_all_scores=True,
        device=device
    )


def evaluate_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    text_column: str = "text",
    label_column: str = "label",
    batch_size: int = 32,
    device: int = -1
) -> Dict[str, Any]:
    """
    Evaluate model on dataset and return comprehensive metrics.
    
    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        dataset: Dataset to evaluate on
        text_column: Name of text column
        label_column: Name of label column
        batch_size: Batch size for inference
        device: Device to run on
    
    Returns:
        Dictionary containing metrics and predictions
    
    Example:
        >>> results = evaluate_model(model, tokenizer, test_dataset)
        >>> print(f"Accuracy: {results['accuracy']:.4f}")
    """
    from torch.utils.data import DataLoader
    from transformers import default_data_collator
    import torch
    
    # Store labels before tokenization
    all_labels_original = list(dataset[label_column])
    
    # Tokenize dataset
    def tokenize(examples):
        return tokenizer(
            examples[text_column],
            truncation=True,
            padding="max_length",
            max_length=128
        )
    
    tokenized = dataset.map(tokenize, batched=True)
    
    # Check which columns are available and set format accordingly
    available_cols = tokenized.column_names
    format_cols = ["input_ids", "attention_mask"]
    if label_column in available_cols:
        format_cols.append(label_column)
    
    tokenized.set_format(type="torch", columns=format_cols)
    
    # Create dataloader
    dataloader = DataLoader(tokenized, batch_size=batch_size, collate_fn=default_data_collator)
    
    # Set device
    device_obj = torch.device("cuda" if device >= 0 and torch.cuda.is_available() else "cpu")
    model.to(device_obj)
    model.eval()
    
    # Predict
    all_preds = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Move only input tensors to device
            inputs = {
                "input_ids": batch["input_ids"].to(device_obj),
                "attention_mask": batch["attention_mask"].to(device_obj)
            }
            outputs = model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(predictions.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels_original)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
    
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "per_class_support": support.tolist(),
        "predictions": all_preds.tolist(),
        "labels": all_labels.tolist()
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    figsize: Tuple[int, int] = (10, 8),
    normalize: bool = False,
    save_path: Optional[str] = None,
    title: str = "Confusion Matrix"
) -> None:
    """
    Plot confusion matrix with enhanced styling.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of label names
        figsize: Figure size
        normalize: Whether to normalize values
        save_path: Path to save figure (optional)
        title: Plot title
    
    Example:
        >>> plot_confusion_matrix(
        ...     y_true, y_pred, list(id2label.values()),
        ...     save_path="results/figures/confusion_matrix.png"
        ... )
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title = f"{title} (Normalized)"
    else:
        fmt = 'd'
    
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
    )
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Confusion matrix saved to {save_path}")
    
    plt.show()


def plot_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Create visual classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of label names
        figsize: Figure size
        save_path: Path to save figure
    
    Example:
        >>> plot_classification_report(y_true, y_pred, list(id2label.values()))
    """
    report = classification_report(
        y_true, y_pred,
        target_names=labels,
        output_dict=True,
        zero_division=0
    )
    
    # Extract per-class metrics
    metrics_df = pd.DataFrame({
        label: {
            'Precision': report[label]['precision'],
            'Recall': report[label]['recall'],
            'F1-Score': report[label]['f1-score']
        }
        for label in labels
    }).T
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    metrics_df.plot(kind='bar', ax=ax, width=0.8)
    
    ax.set_xlabel('Emotion', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Per-Class Classification Metrics', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.legend(loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Classification report saved to {save_path}")
    
    plt.show()


def analyze_emotion_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: Dict[int, str],
    top_n: int = 5
) -> pd.DataFrame:
    """
    Find most commonly confused emotion pairs.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        id2label: Mapping from IDs to label names
        top_n: Number of top confusions to return
    
    Returns:
        DataFrame with most confused pairs
    
    Example:
        >>> confusions = analyze_emotion_confusion(y_true, y_pred, id2label)
        >>> print(confusions)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Find off-diagonal elements (misclassifications)
    confusions = []
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j and cm[i, j] > 0:
                confusions.append({
                    'true_emotion': id2label[i],
                    'predicted_emotion': id2label[j],
                    'count': cm[i, j],
                    'percentage_of_true': (cm[i, j] / cm[i].sum() * 100) if cm[i].sum() > 0 else 0
                })
    
    df = pd.DataFrame(confusions)
    df = df.sort_values('count', ascending=False).head(top_n)
    
    return df


def group_emotions_and_evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: Dict[int, str],
    emotion_groups: Dict[str, List[str]]
) -> Dict[str, float]:
    """
    Group emotions into categories and evaluate.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        id2label: Mapping from IDs to label names
        emotion_groups: Dictionary mapping group names to emotion lists
                       e.g., {"positive": ["joy", "love"], "negative": ["sadness"]}
    
    Returns:
        Dictionary of accuracy scores per group
    
    Example:
        >>> groups = {"positive": ["joy", "love"], "negative": ["sadness", "anger"]}
        >>> scores = group_emotions_and_evaluate(y_true, y_pred, id2label, groups)
        >>> print(f"Positive accuracy: {scores['positive']:.4f}")
    """
    # Create reverse mapping
    label2id = {v: k for k, v in id2label.items()}
    
    # Map emotions to groups
    emotion_to_group = {}
    for group, emotions in emotion_groups.items():
        for emotion in emotions:
            emotion_to_group[emotion] = group
    
    # Convert labels to group labels
    def to_group(label_id):
        emotion = id2label[label_id]
        return emotion_to_group.get(emotion, "other")
    
    y_true_grouped = [to_group(label) for label in y_true]
    y_pred_grouped = [to_group(label) for label in y_pred]
    
    # Calculate accuracy per group
    results = {}
    for group in emotion_groups.keys():
        # Get indices for this group
        group_indices = [i for i, g in enumerate(y_true_grouped) if g == group]
        
        if len(group_indices) > 0:
            group_true = [y_true_grouped[i] for i in group_indices]
            group_pred = [y_pred_grouped[i] for i in group_indices]
            results[group] = accuracy_score(group_true, group_pred)
        else:
            results[group] = 0.0
    
    # Overall grouped accuracy
    results['overall_grouped'] = accuracy_score(y_true_grouped, y_pred_grouped)
    
    return results


def compare_models_performance(
    results_dict: Dict[str, Dict[str, float]],
    metric: str = "accuracy",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Compare performance of multiple models.
    
    Args:
        results_dict: Dictionary mapping model names to their metrics
        metric: Metric to compare
        figsize: Figure size
        save_path: Path to save figure
    
    Example:
        >>> results = {
        ...     "BERT-base": {"accuracy": 0.85, "macro_f1": 0.83},
        ...     "RoBERTa-base": {"accuracy": 0.87, "macro_f1": 0.85}
        ... }
        >>> compare_models_performance(results, metric="accuracy")
    """
    models = list(results_dict.keys())
    values = [results_dict[model][metric] for model in models]
    
    plt.figure(figsize=figsize)
    bars = plt.bar(models, values, color='skyblue', edgecolor='navy', alpha=0.7)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=10)
    
    plt.xlabel('Model', fontsize=12)
    plt.ylabel(metric.replace('_', ' ').title(), fontsize=12)
    plt.title(f'Model Comparison - {metric.replace("_", " ").title()}', 
              fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.ylim([0, 1.0])
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Model comparison saved to {save_path}")
    
    plt.show()


def save_evaluation_results(
    results: Dict[str, Any],
    save_path: str
) -> None:
    """
    Save evaluation results to JSON file.
    
    Args:
        results: Dictionary of evaluation results
        save_path: Path to save JSON file
    
    Example:
        >>> save_evaluation_results(results, "results/metrics/bert_base_eval.json")
    """
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"✅ Results saved to {save_path}")
