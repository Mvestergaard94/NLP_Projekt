"""
data_utils.py
Data loading, preprocessing, and management utilities.
"""

from typing import Dict, List, Optional, Tuple, Union
from datasets import load_dataset, Dataset, DatasetDict
from collections import Counter
import pandas as pd
import numpy as np


def load_emotion_dataset(
    dataset_name: str = "atlasia/emotion-detection",
    split: Optional[str] = None,
    sample_size: Optional[int] = None,
) -> Union[Dataset, DatasetDict]:
    
    
    """
    Load emotion detection dataset from HuggingFace.
    
    Args:
        dataset_name: HuggingFace dataset identifier
        split: Specific split to load (e.g., "train", "test")
               If None, loads all splits
        sample_size: Number of examples to sample (for quick testing)
                    If None, loads full dataset
    
    Returns:
        Dataset or DatasetDict object
    
    Example:
        >>> # Load full dataset
        >>> ds = load_emotion_dataset("atlasia/emotion-detection")
        >>> 
        >>> # Load just training split
        >>> train_ds = load_emotion_dataset("atlasia/emotion-detection", split="train")
        >>> 
        >>> # Load small sample for testing
        >>> sample_ds = load_emotion_dataset("atlasia/emotion-detection", 
        ...                                   split="train", sample_size=100)
    """
    if sample_size is not None:
        # Load subset for quick testing
        split_str = split if split else "train"
        split_str = f"{split_str}[:{sample_size}]"
        return load_dataset(dataset_name, split=split_str)
    
    return load_dataset(dataset_name, split=split)


def get_label_mappings(dataset: Dataset, label_column: str = "label") -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Create bidirectional label mappings from dataset.
    
    Args:
        dataset: HuggingFace Dataset object
        label_column: Name of the label column
    
    Returns:
        Tuple of (label2id, id2label) dictionaries
    
    Example:
        >>> label2id, id2label = get_label_mappings(dataset)
        >>> print(label2id)
        {'joy': 0, 'sadness': 1, 'anger': 2, ...}
    """
    # Get unique labels and sort them for consistency
    labels = sorted(list(set(dataset[label_column])))
    
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    
    return label2id, id2label


def map_labels_to_ids(
    dataset: Dataset,
    label2id: Dict[str, int],
    label_column: str = "label"
) -> Dataset:
    """
    Convert string labels to integer IDs in dataset.
    
    Args:
        dataset: HuggingFace Dataset object
        label2id: Mapping from label strings to integer IDs
        label_column: Name of the label column to convert
    
    Returns:
        Dataset with converted labels
    
    Example:
        >>> label2id = {'joy': 0, 'sadness': 1}
        >>> dataset = map_labels_to_ids(dataset, label2id)
    """
    def convert_labels(example: Dict) -> Dict:
        example[label_column] = label2id[example[label_column]]
        return example
    
    return dataset.map(convert_labels)


def split_dataset(
    dataset: Dataset,
    test_size: float = 0.15,
    validation_size: float = 0.15,
    seed: int = 42,
    stratify_column: Optional[str] = "label"
) -> DatasetDict:
    """
    Split dataset into train/validation/test sets.
    
    Args:
        dataset: HuggingFace Dataset to split
        test_size: Proportion for test set (0.0 to 1.0)
        validation_size: Proportion for validation set (0.0 to 1.0)
        seed: Random seed for reproducibility
        stratify_column: Column to use for stratified splitting
                        (ensures balanced label distribution)
    
    Returns:
        DatasetDict with 'train', 'validation', and 'test' splits
    
    Example:
        >>> splits = split_dataset(dataset, test_size=0.2, validation_size=0.1)
        >>> print(f"Train: {len(splits['train'])}, Val: {len(splits['validation'])}")
    """
    # First split: separate test set
    temp_split = dataset.train_test_split(
        test_size=test_size,
        seed=seed,
        stratify_by_column=stratify_column
    )
    
    # Second split: separate validation from remaining training data
    # Adjust validation size relative to remaining data
    adjusted_val_size = validation_size / (1 - test_size)
    
    train_val_split = temp_split["train"].train_test_split(
        test_size=adjusted_val_size,
        seed=seed,
        stratify_by_column=stratify_column
    )
    
    return DatasetDict({
        "train": train_val_split["train"],
        "validation": train_val_split["test"],
        "test": temp_split["test"]
    })


def analyze_label_distribution(
    dataset: Dataset,
    label_column: str = "label",
    id2label: Optional[Dict[int, str]] = None
) -> pd.DataFrame:
    """
    Analyze and return label distribution statistics.
    
    Args:
        dataset: HuggingFace Dataset
        label_column: Name of label column
        id2label: Optional mapping from IDs to label names
    
    Returns:
        DataFrame with label statistics (count, percentage)
    
    Example:
        >>> stats = analyze_label_distribution(dataset, id2label=id2label)
        >>> print(stats)
               label  count  percentage
        0        joy    500       25.0%
        1    sadness    450       22.5%
    """
    labels = dataset[label_column]
    counter = Counter(labels)
    
    total = len(labels)
    stats = []
    
    for label, count in sorted(counter.items()):
        label_name = id2label[label] if id2label else str(label)
        percentage = (count / total) * 100
        stats.append({
            "label": label_name,
            "count": count,
            "percentage": f"{percentage:.2f}%"
        })
    
    return pd.DataFrame(stats)


def check_class_imbalance(
    dataset: Dataset,
    label_column: str = "label",
    threshold: float = 2.0
) -> Dict[str, Union[bool, float, str]]:
    """
    Check if dataset has class imbalance issues.
    
    Args:
        dataset: HuggingFace Dataset
        label_column: Name of label column
        threshold: Ratio threshold for imbalance warning
                  (max_count / min_count)
    
    Returns:
        Dictionary with imbalance analysis results
    
    Example:
        >>> result = check_class_imbalance(dataset)
        >>> if result['is_imbalanced']:
        ...     print(f"Warning: {result['message']}")
    """
    labels = dataset[label_column]
    counter = Counter(labels)
    
    counts = list(counter.values())
    max_count = max(counts)
    min_count = min(counts)
    ratio = max_count / min_count if min_count > 0 else float('inf')
    
    is_imbalanced = ratio > threshold
    
    return {
        "is_imbalanced": is_imbalanced,
        "ratio": ratio,
        "max_count": max_count,
        "min_count": min_count,
        "message": (
            f"Dataset is imbalanced (ratio: {ratio:.2f}x). "
            f"Consider using class weights or resampling."
            if is_imbalanced else "Dataset is reasonably balanced."
        )
    }


def get_class_weights(
    dataset: Dataset,
    label_column: str = "label",
    method: str = "balanced"
) -> np.ndarray:
    """
    Calculate class weights for handling imbalanced datasets.
    
    Args:
        dataset: HuggingFace Dataset
        label_column: Name of label column
        method: Weight calculation method ("balanced" or "inverse")
    
    Returns:
        Array of class weights
    
    Example:
        >>> weights = get_class_weights(dataset)
        >>> # Use weights in loss function or during training
    """
    from sklearn.utils.class_weight import compute_class_weight
    
    labels = np.array(dataset[label_column])
    unique_labels = np.unique(labels)
    
    if method == "balanced":
        weights = compute_class_weight(
            class_weight="balanced",
            classes=unique_labels,
            y=labels
        )
    else:  # inverse
        counter = Counter(labels)
        total = len(labels)
        weights = np.array([total / counter[label] for label in unique_labels])
    
    return weights


def prepare_dataset_for_training(
    dataset_name: str = "AIMH/SWMH",
    text_column: str = "text",
    label_column: str = "label",
    test_size: float = 0.15,
    validation_size: float = 0.15,
    sample_size: Optional[int] = None,
    seed: int = 42
) -> Tuple[DatasetDict, Dict[str, int], Dict[int, str]]:
    """
    Complete pipeline to load and prepare dataset for training.
    
    This is a convenience function that:
    1. Loads the dataset (uses existing splits if available)
    2. Creates label mappings
    3. Converts labels to IDs
    4. Splits into train/val/test (only if not already split)
    
    Args:
        dataset_name: HuggingFace dataset identifier
        text_column: Name of text column
        label_column: Name of label column
        test_size: Proportion for test set (only used if dataset has no splits)
        validation_size: Proportion for validation set (only used if dataset has no splits)
        sample_size: Optional sample size for testing
        seed: Random seed
    
    Returns:
        Tuple of (dataset_splits, label2id, id2label)
    
    Example:
        >>> splits, label2id, id2label = prepare_dataset_for_training(
        ...     "AIMH/SWMH",
        ...     sample_size=1000  # Quick test with 1000 examples
        ... )
        >>> print(f"Train size: {len(splits['train'])}")
    """
    # Try to load dataset with all splits
    from datasets import load_dataset as hf_load_dataset
    
    full_dataset = hf_load_dataset(dataset_name)
    
    # Check if dataset already has train/validation/test splits
    has_all_splits = all(split in full_dataset for split in ['train', 'validation', 'test'])
    
    if has_all_splits:
        # Use existing splits
        print(f"Using existing dataset splits...")
        
        if sample_size is not None:
            # Sample from each split proportionally
            splits = DatasetDict({
                'train': full_dataset['train'].select(range(min(sample_size, len(full_dataset['train'])))),
                'validation': full_dataset['validation'].select(range(min(sample_size // 4, len(full_dataset['validation'])))),
                'test': full_dataset['test'].select(range(min(sample_size // 4, len(full_dataset['test']))))
            })
        else:
            splits = DatasetDict({
                'train': full_dataset['train'],
                'validation': full_dataset['validation'],
                'test': full_dataset['test']
            })
        
        # Create label mappings from training set
        label2id, id2label = get_label_mappings(splits['train'], label_column)
        
        # Convert labels to IDs for all splits
        splits = DatasetDict({
            split_name: map_labels_to_ids(split_data, label2id, label_column)
            for split_name, split_data in splits.items()
        })
        
    else:
        # Fall back to manual splitting
        print(f"Dataset has no predefined splits, creating them...")
        
        dataset = load_emotion_dataset(
            dataset_name,
            split="train",
            sample_size=sample_size
        )
        
        # Create label mappings
        label2id, id2label = get_label_mappings(dataset, label_column)
        
        # Convert labels to IDs
        dataset = map_labels_to_ids(dataset, label2id, label_column)
        
        # Split dataset
        splits = split_dataset(
            dataset,
            test_size=test_size,
            validation_size=validation_size,
            seed=seed,
            stratify_column=label_column
        )
    
    return splits, label2id, id2label
