"""
model_utils.py
Enhanced model loading, tokenization, and training utilities.
"""

from typing import Any, Callable, Dict, Optional, Tuple
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    PreTrainedTokenizer,
    PreTrainedModel
)
from datasets import Dataset
import numpy as np
import torch
from pathlib import Path
import json


def get_tokenizer_and_model(
    model_name: str,
    num_labels: int,
    label2id: Optional[Dict[str, int]] = None,
    id2label: Optional[Dict[int, str]] = None,
    cache_dir: Optional[str] = None
) -> Tuple[PreTrainedTokenizer, PreTrainedModel]:
    """
    Load tokenizer and model for sequence classification.
    
    Args:
        model_name: HuggingFace model identifier (e.g., 'bert-base-uncased')
        num_labels: Number of classification labels
        label2id: Optional mapping from label names to IDs
        id2label: Optional mapping from IDs to label names
        cache_dir: Optional directory to cache downloaded models
    
    Returns:
        Tuple of (tokenizer, model)
    
    Example:
        >>> tokenizer, model = get_tokenizer_and_model(
        ...     "bert-base-uncased",
        ...     num_labels=6,
        ...     label2id=label2id,
        ...     id2label=id2label
        ... )
    """
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        cache_dir=cache_dir
    )
    
    # Load model with label mappings
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        cache_dir=cache_dir,
        ignore_mismatched_sizes=True,  # Handle different head sizes
        use_safetensors=True  # Use safetensors to avoid torch.load security issues
    )
    
    return tokenizer, model


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    text_column: str = "text",
    max_length: int = 128,
    padding: str = "max_length",
    truncation: bool = True
) -> Dataset:
    """
    Tokenize a HuggingFace Dataset.
    
    Args:
        dataset: Dataset to tokenize
        tokenizer: HuggingFace tokenizer
        text_column: Name of column containing text
        max_length: Maximum sequence length
        padding: Padding strategy ("max_length", "longest", or "do_not_pad")
        truncation: Whether to truncate sequences longer than max_length
    
    Returns:
        Tokenized dataset with input_ids and attention_mask
    
    Example:
        >>> tokenized = tokenize_dataset(dataset, tokenizer, max_length=128)
    """
    def tokenize_function(examples: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            examples[text_column],
            truncation=truncation,
            padding=padding,
            max_length=max_length
        )
    
    return dataset.map(tokenize_function, batched=True)


def compute_metrics(pred: Any) -> Dict[str, float]:
    """
    Compute evaluation metrics for the Trainer.
    
    Calculates accuracy, macro F1, and weighted F1 scores.
    
    Args:
        pred: Predictions object from Trainer (contains predictions and labels)
    
    Returns:
        Dictionary of metric names and values
    
    Example:
        >>> # Used automatically by Trainer
        >>> trainer = Trainer(..., compute_metrics=compute_metrics)
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
    
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    
    # Calculate metrics
    accuracy = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    
    # Per-class metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )
    
    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
    }
    
    return metrics


def make_training_args(
    output_dir: str,
    epochs: int = 3,
    per_device_batch_size: int = 16,
    learning_rate: float = 1e-5,
    weight_decay: float = 0.05,
    warmup_steps: int = 500,
    fp16: bool = False,
    seed: int = 42,
    logging_steps: int = 50,
    save_total_limit: int = 2,
    load_best_model_at_end: bool = True,
    metric_for_best_model: str = "macro_f1",
    greater_is_better: bool = True,
    eval_strategy: str = "epoch",
    save_strategy: str = "epoch"
) -> TrainingArguments:
    """
    Create TrainingArguments with sensible defaults.
    
    Args:
        output_dir: Directory to save model checkpoints
        epochs: Number of training epochs
        per_device_batch_size: Batch size per device
        learning_rate: Learning rate
        weight_decay: Weight decay for regularization
        warmup_steps: Number of warmup steps for learning rate scheduler
        fp16: Whether to use mixed precision training (faster on GPU)
        seed: Random seed for reproducibility
        logging_steps: Log every N steps
        save_total_limit: Maximum number of checkpoints to keep
        load_best_model_at_end: Load best model after training
        metric_for_best_model: Metric to use for best model selection
        greater_is_better: Whether higher metric is better
        eval_strategy: When to evaluate ("epoch", "steps", "no")
        save_strategy: When to save checkpoints
    
    Returns:
        TrainingArguments object
    
    Example:
        >>> args = make_training_args(
        ...     output_dir="models/bert-base",
        ...     epochs=5,
        ...     per_device_batch_size=32
        ... )
    """
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        fp16=fp16,
        seed=seed,
        logging_steps=logging_steps,
        logging_dir=f"{output_dir}/logs",
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        save_total_limit=save_total_limit,
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=greater_is_better,
        report_to=[],  # Disable reporting to avoid issues
        push_to_hub=False,
    )


def train_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    training_args: TrainingArguments,
    compute_metrics_fn: Optional[Callable] = None,
    early_stopping_patience: Optional[int] = None,
    use_wandb: bool = True
) -> Trainer:
    """
    Train a model using HuggingFace Trainer with optional W&B logging.
    
    Args:
        model: Model to train
        tokenizer: Tokenizer (needed for data collation)
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset
        training_args: Training arguments
        compute_metrics_fn: Function to compute metrics (default: compute_metrics)
        early_stopping_patience: Number of evaluations with no improvement
                                before stopping. None = no early stopping
        use_wandb: Whether to enable W&B logging (default: True)
    
    Returns:
        Trained Trainer object
    
    Example:
        >>> trainer = train_model(
        ...     model, tokenizer, train_ds, eval_ds, args,
        ...     early_stopping_patience=3,
        ...     use_wandb=True
        ... )
        >>> trainer.save_model("models/my-model-final")
    """
    # Set compute metrics function
    if compute_metrics_fn is None:
        compute_metrics_fn = compute_metrics
    
    # Prepare callbacks
    callbacks = []
    if early_stopping_patience is not None:
        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)
        )
    
    # Add W&B callback if enabled
    if use_wandb:
        try:
            import wandb
            # Check if wandb is already initialized, if not skip the custom callback
            if wandb.run is None:
                # Initialize wandb if not already done
                wandb.init(project="emotion-detection-nlp", reinit=True)
            training_args = training_args.__class__(
                **{k: v for k, v in training_args.to_dict().items() if k != 'report_to'},
                report_to=["wandb"]
            )
        except Exception as e:
            print(f"⚠️ W&B setup issue: {e}. Continuing without W&B.")
            use_wandb = False
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_fn,
        callbacks=callbacks
    )
    
    # Train
    trainer.train()
    
    return trainer


def save_model_and_metadata(
    trainer: Trainer,
    save_dir: str,
    label2id: Dict[str, int],
    id2label: Dict[int, str],
    training_args: TrainingArguments,
    metrics: Optional[Dict[str, float]] = None
) -> None:
    """
    Save model, tokenizer, and metadata to directory.
    
    Args:
        trainer: Trained Trainer object
        save_dir: Directory to save to
        label2id: Label to ID mapping
        id2label: ID to label mapping
        training_args: Training arguments used
        metrics: Optional evaluation metrics to save
    
    Example:
        >>> save_model_and_metadata(
        ...     trainer, "models/bert-base-final",
        ...     label2id, id2label, args, metrics
        ... )
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Save model and tokenizer
    trainer.save_model(str(save_path))
    
    # Save metadata
    metadata = {
        "label2id": label2id,
        "id2label": id2label,
        "num_labels": len(label2id),
        "training_args": {
            "num_epochs": training_args.num_train_epochs,
            "batch_size": training_args.per_device_train_batch_size,
            "learning_rate": training_args.learning_rate,
            "weight_decay": training_args.weight_decay,
            "seed": training_args.seed,
        }
    }
    
    if metrics:
        metadata["final_metrics"] = metrics
    
    with open(save_path / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Model and metadata saved to {save_path}")


def load_model_and_metadata(
    model_dir: str
) -> Tuple[PreTrainedModel, PreTrainedTokenizer, Dict[str, Any]]:
    """
    Load model, tokenizer, and metadata from directory.
    
    Args:
        model_dir: Directory containing saved model
    
    Returns:
        Tuple of (model, tokenizer, metadata)
    
    Example:
        >>> model, tokenizer, metadata = load_model_and_metadata("models/bert-base-final")
        >>> print(f"Labels: {metadata['id2label']}")
    """
    model_path = Path(model_dir)
    
    # Load model and tokenizer
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    
    # Load metadata
    metadata_path = model_path / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {}
    
    return model, tokenizer, metadata


def count_parameters(model: PreTrainedModel) -> Dict[str, int]:
    """
    Count trainable and total parameters in model.
    
    Args:
        model: PyTorch model
    
    Returns:
        Dictionary with parameter counts
    
    Example:
        >>> params = count_parameters(model)
        >>> print(f"Total params: {params['total']:,}")
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "total": total_params,
        "trainable": trainable_params,
        "non_trainable": total_params - trainable_params
    }


def get_model_size_mb(model: PreTrainedModel) -> float:
    """
    Estimate model size in megabytes.
    
    Args:
        model: PyTorch model
    
    Returns:
        Approximate size in MB
    
    Example:
        >>> size = get_model_size_mb(model)
        >>> print(f"Model size: {size:.2f} MB")
    """
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    size_mb = (param_size + buffer_size) / (1024 ** 2)
    return size_mb


# Convenience function for the full training pipeline
def train_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    training_args: TrainingArguments
) -> Trainer:
    """
    Simple wrapper for training (backward compatibility).
    
    Args:
        model: Model to train
        tokenizer: Tokenizer
        train_dataset: Training data
        eval_dataset: Evaluation data
        training_args: Training arguments
    
    Returns:
        Trained Trainer object
    """
    return train_model(model, tokenizer, train_dataset, eval_dataset, training_args)
