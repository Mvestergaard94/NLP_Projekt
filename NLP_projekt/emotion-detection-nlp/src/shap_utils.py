"""
shap_utils.py
Model interpretability utilities using Captum (built for PyTorch/transformers).
Provides attribution analysis for understanding model predictions.
"""

from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
from transformers import PreTrainedModel, PreTrainedTokenizer
from pathlib import Path
import torch
from captum.attr import LayerIntegratedGradients


def create_shap_explainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    background_texts: Optional[List[str]] = None,
    max_background_samples: int = 100
):
    """
    Create explainer for transformer model using Captum.

    Returns a tuple of (model, tokenizer, lig) where lig is LayerIntegratedGradients.

    Args:
        model: Trained model
        tokenizer: Tokenizer
        background_texts: Not used (kept for compatibility)
        max_background_samples: Not used (kept for compatibility)

    Returns:
        Tuple of (model, tokenizer, explainer)

    Example:
        >>> explainer = create_shap_explainer(model, tokenizer)
    """
    # Set model to eval mode
    model.eval()

    # Create layer integrated gradients explainer
    # Use the embedding layer for attribution
    lig = LayerIntegratedGradients(
        lambda *args: model(*args).logits,
        model.bert.embeddings if hasattr(model, 'bert') else model.roberta.embeddings
    )

    return model, tokenizer, lig


def explain_predictions(
    explainer: Tuple[PreTrainedModel, PreTrainedTokenizer, Any],
    texts: List[str],
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Generate attribution explanations for text predictions using Captum.

    Args:
        explainer: Tuple of (model, tokenizer, lig)
        texts: List of texts to explain
        class_names: Optional list of class names

    Returns:
        Dictionary with attributions, tokens, and predictions

    Example:
        >>> results = explain_predictions(explainer, ["I am happy", "I am sad"])
    """
    model, tokenizer, lig = explainer

    all_attributions = []
    all_tokens = []
    all_predictions = []

    for text in texts:
        # Tokenize
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']

        # Get prediction
        with torch.no_grad():
            outputs = model(**inputs)
            pred_class = torch.argmax(outputs.logits, dim=1).item()

        # Compute attributions
        attributions = lig.attribute(
            inputs=input_ids,
            target=pred_class,
            additional_forward_args=(attention_mask,),
            n_steps=50
        )

        # Sum attributions across embedding dimension
        attributions = attributions.sum(dim=-1).squeeze(0)
        attributions = attributions / torch.norm(attributions)
        attributions = attributions.cpu().detach().numpy()

        # Get tokens
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

        all_attributions.append(attributions)
        all_tokens.append(tokens)
        all_predictions.append(pred_class)

    return {
        'attributions': all_attributions,
        'tokens': all_tokens,
        'predictions': all_predictions,
        'texts': texts
    }


def plot_shap_text(
    results: Dict[str, Any],
    index: int = 0,
    class_index: Optional[int] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Plot attribution values for a single text example.

    Args:
        results: Results dictionary from explain_predictions
        index: Index of example to plot
        class_index: Not used (kept for compatibility)
        save_path: Path to save figure

    Example:
        >>> plot_shap_text(results, index=0, save_path="results/example_0.png")
    """
    tokens = results['tokens'][index]
    attributions = results['attributions'][index]

    # Create visualization
    fig, ax = plt.subplots(figsize=(15, 3))

    # Normalize attributions for color mapping
    abs_max = np.abs(attributions).max()
    normalized_attrs = attributions / (abs_max + 1e-10)

    # Plot tokens with color based on attribution
    for i, (token, attr) in enumerate(zip(tokens, normalized_attrs)):
        color = plt.cm.RdYlGn((attr + 1) / 2)  # Map [-1, 1] to [0, 1]
        ax.text(i, 0, token, ha='center', va='center',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.8, pad=0.3),
                fontsize=10)

    ax.set_xlim(-0.5, len(tokens) - 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.axis('off')
    ax.set_title(f'Token Attributions (Prediction: class {results["predictions"][index]})', fontsize=12)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Attribution plot saved to {save_path}")

    plt.show()
