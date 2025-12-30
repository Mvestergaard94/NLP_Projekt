"""
config.py
Configuration management for the emotion detection project.
Loads configuration from YAML file and provides easy access to settings.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


class Config:
    """
    Configuration manager for the project.
    
    Loads and provides access to all configuration settings from config.yaml.
    
    Attributes:
        config_path: Path to the configuration YAML file
        _config: Internal dictionary storing all configuration
    """
    
    def __init__(self, config_path: str = "config.yaml") -> None:
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path: Path to configuration file (default: "config.yaml")
        
        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If config file is malformed
        """
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(self.config_path, "r", encoding="utf-8") as f:
            self._config: Dict[str, Any] = yaml.safe_load(f)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Supports nested keys using dot notation (e.g., "training.batch_size").
        
        Args:
            key: Configuration key (can use dot notation for nested values)
            default: Default value if key not found
        
        Returns:
            Configuration value or default
        
        Example:
            >>> config = Config()
            >>> config.get("training.batch_size")
            16
        """
        keys = key.split(".")
        value = self._config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    @property
    def baseline_models(self) -> List[str]:
        """Get list of baseline models."""
        return self.get("models.baseline", [])
    
    @property
    def bert_models(self) -> List[str]:
        """Get list of BERT models for comparison."""
        return self.get("models.comparison.bert", [])
    
    @property
    def roberta_models(self) -> List[str]:
        """Get list of RoBERTa models for comparison."""
        return self.get("models.comparison.roberta", [])
    
    @property
    def num_epochs(self) -> int:
        """Get number of training epochs."""
        return self.get("training.num_epochs", 3)
    
    @property
    def batch_size(self) -> int:
        """Get training batch size."""
        return self.get("training.batch_size", 16)
    
    @property
    def learning_rate(self) -> float:
        """Get learning rate."""
        lr = self.get("training.learning_rate", 2e-5)
        return float(lr)
    
    @property
    def max_length(self) -> int:
        """Get maximum sequence length for tokenization."""
        return self.get("training.max_length", 128)
    
    @property
    def seed(self) -> int:
        """Get random seed for reproducibility."""
        return self.get("training.seed", 42)
    
    @property
    def dataset_name(self) -> str:
        """Get dataset name/path."""
        return self.get("dataset.name", "atlasia/emotion-detection")
    
    @property
    def text_column(self) -> str:
        """Get name of text column in dataset."""
        return self.get("dataset.text_column", "text")
    
    @property
    def label_column(self) -> str:
        """Get name of label column in dataset."""
        return self.get("dataset.label_column", "label")
    
    @property
    def models_dir(self) -> Path:
        """Get path to models directory."""
        return Path(self.get("paths.models_dir", "models"))
    
    @property
    def results_dir(self) -> Path:
        """Get path to results directory."""
        return Path(self.get("paths.results_dir", "results"))
    
    @property
    def figures_dir(self) -> Path:
        """Get path to figures directory."""
        return Path(self.get("paths.figures_dir", "results/figures"))
    
    @property
    def emotion_groups(self) -> Dict[str, List[str]]:
        """
        Get emotion groupings for analysis.
        
        Returns:
            Dictionary mapping group names to lists of emotions
            Example: {"positive": ["joy", "love"], "negative": ["sadness", "anger"]}
        """
        return self.get("evaluation.emotion_groups", {})
    
    def save(self, output_path: Optional[str] = None) -> None:
        """
        Save current configuration to YAML file.
        
        Args:
            output_path: Path to save config (default: original config_path)
        """
        save_path = Path(output_path) if output_path else self.config_path
        
        with open(save_path, "w", encoding="utf-8") as f:
            yaml.dump(self._config, f, default_flow_style=False, indent=2)
    
    def __repr__(self) -> str:
        """String representation of config."""
        return f"Config(config_path='{self.config_path}')"
    
    def __str__(self) -> str:
        """Pretty print configuration."""
        return yaml.dump(self._config, default_flow_style=False, indent=2)


# Convenience function to load config
def load_config(config_path: str = "config.yaml") -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Config object
    
    Example:
        >>> config = load_config()
        >>> print(config.batch_size)
        16
    """
    return Config(config_path)
