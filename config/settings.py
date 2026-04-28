"""
Configuration Manager for Federated Multi-Agent Tool-Using IoT System

Purpose:
--------
Centralized configuration loading from .env file. Provides easy access to all
system parameters through a single Config class, ensuring consistency across
the entire project.

Features:
---------
- Loads environment variables from .env
- Type conversion for different parameter types
- Path creation and validation
- Fallback defaults for missing values
- Debug logging of configuration
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv


class Config:
    """
    Configuration manager that loads environment variables and provides
    typed access to configuration parameters.
    """
    
    def __init__(self, env_file: str = ".env"):
        """
        Initialize configuration by loading .env file.
        
        Args:
            env_file: Path to .env file (relative or absolute)
        """
        # Load environment variables
        env_path = Path(env_file)
        if env_path.exists():
            load_dotenv(env_path)
        else:
            load_dotenv()
        
        # Create necessary directories
        self._ensure_directories()
    
    def _ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        directories = [
            self.data_raw_path,
            self.data_processed_path,
            self.data_splits_path,
            self.checkpoint_dir,
            self.models_dir,
            self.log_dir,
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def _get_str(self, key: str, default: str = "") -> str:
        """Get string environment variable."""
        return os.getenv(key, default)
    
    def _get_int(self, key: str, default: int = 0) -> int:
        """Get integer environment variable."""
        value = os.getenv(key, str(default))
        try:
            return int(value)
        except ValueError:
            return default
    
    def _get_float(self, key: str, default: float = 0.0) -> float:
        """Get float environment variable."""
        value = os.getenv(key, str(default))
        try:
            return float(value)
        except ValueError:
            return default
    
    def _get_bool(self, key: str, default: bool = False) -> bool:
        """Get boolean environment variable."""
        value = os.getenv(key, str(default)).lower()
        return value in ("true", "1", "yes", "on")
    
    # ========================================================================
    # DATA PATHS
    # ========================================================================
    
    @property
    def data_raw_path(self) -> str:
        """Path to raw data directory."""
        return self._get_str("DATA_RAW_PATH", "./nbaiot-dataset")
    
    @property
    def data_processed_path(self) -> str:
        """Path to processed data directory."""
        return self._get_str("DATA_PROCESSED_PATH", "./data/processed")
    
    @property
    def data_splits_path(self) -> str:
        """Path to client data splits directory."""
        return self._get_str("DATA_SPLITS_PATH", "./data/splits")
    
    @property
    def dataset_name(self) -> str:
        """Name of dataset being used."""
        return self._get_str("DATASET_NAME", "N-BaIoT")
    
    # ========================================================================
    # MODEL & CHECKPOINT PATHS
    # ========================================================================
    
    @property
    def checkpoint_dir(self) -> str:
        """Path to checkpoint directory."""
        return self._get_str("CHECKPOINT_DIR", "./checkpoints")
    
    @property
    def models_dir(self) -> str:
        """Path to models directory."""
        return self._get_str("MODELS_DIR", "./checkpoints/models")
    
    @property
    def log_dir(self) -> str:
        """Path to logs directory."""
        return self._get_str("LOG_DIR", "./logs")
    
    # ========================================================================
    # DATASET PARAMETERS
    # ========================================================================
    
    @property
    def num_features(self) -> int:
        """Number of input features."""
        return self._get_int("NUM_FEATURES", 115)
    
    @property
    def test_size(self) -> float:
        """Test set fraction."""
        return self._get_float("TEST_SIZE", 0.2)
    
    @property
    def random_state(self) -> int:
        """Random seed for reproducibility."""
        return self._get_int("RANDOM_STATE", 42)
    
    @property
    def scaler_type(self) -> str:
        """Type of feature scaler."""
        return self._get_str("SCALER_TYPE", "StandardScaler")
    
    # ========================================================================
    # FEDERATED LEARNING PARAMETERS
    # ========================================================================
    
    @property
    def num_clients(self) -> int:
        """Number of federated learning clients."""
        return self._get_int("NUM_CLIENTS", 5)
    
    @property
    def num_rounds(self) -> int:
        """Number of federated learning rounds."""
        return self._get_int("NUM_ROUNDS", 10)
    
    @property
    def client_fraction(self) -> float:
        """Fraction of clients per FL round."""
        return self._get_float("CLIENT_FRACTION", 0.8)
    
    @property
    def batch_size(self) -> int:
        """Batch size for training."""
        return self._get_int("BATCH_SIZE", 32)
    
    @property
    def local_epochs(self) -> int:
        """Number of local training epochs per FL round."""
        return self._get_int("LOCAL_EPOCHS", 100)
    
    @property
    def learning_rate(self) -> float:
        """Learning rate for optimization."""
        return self._get_float("LEARNING_RATE", 0.001)
    
    @property
    def weight_decay(self) -> float:
        """Weight decay (L2 regularization)."""
        return self._get_float("WEIGHT_DECAY", 1e-5)
    
    @property
    def early_stopping_patience(self) -> int:
        """Number of epochs without improvement before early stopping."""
        return self._get_int("EARLY_STOPPING_PATIENCE", 10)
    
    @property
    def early_stopping_min_delta(self) -> float:
        """Minimum improvement threshold for early stopping."""
        return self._get_float("EARLY_STOPPING_MIN_DELTA", 0.0001)
    
    # ========================================================================
    # TOOL SELECTOR MODEL PARAMETERS
    # ========================================================================
    
    @property
    def model_hidden_size(self) -> int:
        """Hidden layer size for tool selector MLP."""
        return self._get_int("MODEL_HIDDEN_SIZE", 128)
    
    @property
    def model_num_layers(self) -> int:
        """Number of hidden layers in MLP."""
        return self._get_int("MODEL_NUM_LAYERS", 3)
    
    @property
    def model_dropout(self) -> float:
        """Dropout rate in MLP."""
        return self._get_float("MODEL_DROPOUT", 0.2)
    
    @property
    def model_activation(self) -> str:
        """Activation function type."""
        return self._get_str("MODEL_ACTIVATION", "relu")
    
    # ========================================================================
    # TOOL THRESHOLDS & PARAMETERS
    # ========================================================================
    
    @property
    def anomaly_contamination(self) -> float:
        """Expected contamination ratio for IsolationForest."""
        return self._get_float("ANOMALY_CONTAMINATION", 0.1)
    
    @property
    def anomaly_n_estimators(self) -> int:
        """Number of trees in IsolationForest."""
        return self._get_int("ANOMALY_N_ESTIMATORS", 100)
    
    @property
    def classifier_n_estimators(self) -> int:
        """Number of trees in RandomForest classifier."""
        return self._get_int("CLASSIFIER_N_ESTIMATORS", 100)
    
    @property
    def classifier_max_depth(self) -> int:
        """Maximum depth of RandomForest trees."""
        return self._get_int("CLASSIFIER_MAX_DEPTH", 10)
    
    @property
    def stats_window_size(self) -> int:
        """Window size for statistical analysis."""
        return self._get_int("STATS_WINDOW_SIZE", 50)
    
    @property
    def stats_std_threshold(self) -> float:
        """Standard deviation threshold for anomaly in stats tool."""
        return self._get_float("STATS_STD_THRESHOLD", 2.5)
    
    @property
    def api_cache_size(self) -> int:
        """Cache size for simulated API."""
        return self._get_int("API_CACHE_SIZE", 1000)
    
    @property
    def api_timeout(self) -> int:
        """Timeout for simulated API calls."""
        return self._get_int("API_TIMEOUT", 5)
    
    # ========================================================================
    # PLANNING & DECISION THRESHOLDS
    # ========================================================================
    
    @property
    def confidence_threshold(self) -> float:
        """Confidence threshold for tool selection decisions."""
        return self._get_float("CONFIDENCE_THRESHOLD", 0.7)
    
    @property
    def escalation_threshold(self) -> float:
        """Threshold for escalating to higher-confidence tools."""
        return self._get_float("ESCALATION_THRESHOLD", 0.5)
    
    @property
    def memory_size(self) -> int:
        """Maximum memory buffer size for agent."""
        return self._get_int("MEMORY_SIZE", 100)
    
    @property
    def planner_max_steps(self) -> int:
        """Maximum planning steps for agent decision."""
        return self._get_int("PLANNER_MAX_STEPS", 3)
    
    # ========================================================================
    # COMMUNICATION PARAMETERS
    # ========================================================================
    
    @property
    def enable_agent_communication(self) -> bool:
        """Enable inter-agent communication."""
        return self._get_bool("ENABLE_AGENT_COMMUNICATION", True)
    
    @property
    def communication_frequency(self) -> int:
        """How often agents communicate (in iterations)."""
        return self._get_int("COMMUNICATION_FREQUENCY", 5)
    
    @property
    def summary_window(self) -> int:
        """Window size for summary statistics."""
        return self._get_int("SUMMARY_WINDOW", 10)
    
    # ========================================================================
    # TRAINING & EVALUATION
    # ========================================================================
    
    @property
    def eval_batch_size(self) -> int:
        """Batch size for evaluation."""
        return self._get_int("EVAL_BATCH_SIZE", 64)
    
    @property
    def early_stopping_patience(self) -> int:
        """Patience for early stopping."""
        return self._get_int("EARLY_STOPPING_PATIENCE", 3)
    
    @property
    def early_stopping_min_delta(self) -> float:
        """Minimum improvement for early stopping."""
        return self._get_float("EARLY_STOPPING_MIN_DELTA", 0.001)
    
    # ========================================================================
    # LOGGING & MONITORING
    # ========================================================================
    
    @property
    def log_level(self) -> str:
        """Logging level."""
        return self._get_str("LOG_LEVEL", "INFO")
    
    @property
    def log_format(self) -> str:
        """Log format (simple or detailed)."""
        return self._get_str("LOG_FORMAT", "detailed")
    
    @property
    def save_intervals(self) -> int:
        """Save checkpoints every N rounds."""
        return self._get_int("SAVE_INTERVALS", 5)
    
    @property
    def verbose(self) -> bool:
        """Enable verbose output."""
        return self._get_bool("VERBOSE", True)
    
    # ========================================================================
    # DEVICE & OPTIMIZATION
    # ========================================================================
    
    @property
    def device(self) -> str:
        """Computation device (auto, cuda, cpu)."""
        device_str = self._get_str("DEVICE", "auto")
        if device_str == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device_str
    
    @property
    def num_workers(self) -> int:
        """Number of data loading workers."""
        return self._get_int("NUM_WORKERS", 4)
    
    @property
    def pin_memory(self) -> bool:
        """Pin memory for faster data transfer."""
        return self._get_bool("PIN_MEMORY", True)
    
    @property
    def mixed_precision(self) -> bool:
        """Enable mixed precision training."""
        return self._get_bool("MIXED_PRECISION", False)
    
    # ========================================================================
    # REPRODUCIBILITY
    # ========================================================================
    
    @property
    def seed(self) -> int:
        """Random seed."""
        return self._get_int("SEED", 42)
    
    @property
    def deterministic(self) -> bool:
        """Enable deterministic mode."""
        return self._get_bool("DETERMINISTIC", True)
    
    # ========================================================================
    # UTILITY METHODS
    # ========================================================================
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            # Paths
            "data_raw_path": self.data_raw_path,
            "data_processed_path": self.data_processed_path,
            "data_splits_path": self.data_splits_path,
            "checkpoint_dir": self.checkpoint_dir,
            "log_dir": self.log_dir,
            # Dataset
            "num_features": self.num_features,
            "test_size": self.test_size,
            "random_state": self.random_state,
            # FL Parameters
            "num_clients": self.num_clients,
            "num_rounds": self.num_rounds,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            # Model
            "model_hidden_size": self.model_hidden_size,
            "model_num_layers": self.model_num_layers,
            "model_dropout": self.model_dropout,
            # Device
            "device": self.device,
            "seed": self.seed,
        }
    
    def __repr__(self) -> str:
        """String representation of configuration."""
        return f"<Config: {self.dataset_name}, clients={self.num_clients}, rounds={self.num_rounds}>"


# Global configuration instance
config = Config()
