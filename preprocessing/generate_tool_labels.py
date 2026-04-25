"""
Tool Label Generation Module

Purpose:
--------
Convert raw dataset labels to tool-selection targets. Instead of directly
classifying the traffic, agents learn which tool to use to solve the task.

Label Mapping:
--------------
- Label 0 (Normal traffic) -> Tool 0 (Statistics tool)
- Label 1 (Anomaly) -> Tool 1 (Anomaly detector)
- Label 2,3,... (Attacks) -> Tool 2 (Classifier tool)
- Edge cases -> Tool 3 (API/Database tool)

Features:
---------
- Rule-based label conversion
- Tool distribution statistics
- Per-device tool distribution
- Label validation
"""

import numpy as np
from typing import Dict, Any, Tuple
from pathlib import Path
from config import config


class ToolLabelGenerator:
    """
    Generate tool selection labels from raw dataset labels.
    
    Maps raw classification labels to tool selection task:
    - Agents learn which tool to use
    - Each tool is specialized for certain label types
    - Enables hierarchical and interpretable decision making
    """
    
    # Tool definitions
    TOOLS = {
        0: "stats_tool",           # Statistical analysis for normal traffic
        1: "anomaly_tool",         # Anomaly detection
        2: "classifier_tool",      # Multi-class attack classification
        3: "api_tool",             # External API/database lookup
    }
    
    NUM_TOOLS = len(TOOLS)
    
    def __init__(self):
        """Initialize tool label generator."""
        self.tool_distribution = {}
        self.device_tool_distribution = {}
    
    @staticmethod
    def label_to_tool(label: int) -> int:
        """
        Convert raw label to tool ID.
        
        Rules:
        - Normal (0) -> Stats tool (0)
        - Anomaly (1) -> Anomaly detector (1)
        - Attacks (2+) -> Classifier (2)
        - Uncertain -> API tool (3)
        
        Args:
            label: Raw dataset label
        
        Returns:
            Tool ID (0-3)
        """
        if label == 0:
            return 0  # Stats tool for normal
        elif label == 1:
            return 1  # Anomaly detector
        elif label >= 2:
            return 2  # Classifier for attacks
        else:
            return 3  # API tool for edge cases
    
    def generate_tool_labels(
        self,
        raw_labels: np.ndarray,
        device_ids: np.ndarray = None,
    ) -> np.ndarray:
        """
        Generate tool selection labels from raw labels.
        
        Args:
            raw_labels: Original dataset labels (N,)
            device_ids: Optional device IDs for per-device statistics (N,)
        
        Returns:
            Tool selection labels (N,) with values in {0, 1, 2, 3}
        
        Example:
            >>> gen = ToolLabelGenerator()
            >>> tool_labels = gen.generate_tool_labels(raw_labels)
            >>> print(tool_labels.shape)  # (N,)
            >>> print(np.unique(tool_labels))  # [0 1 2 3]
        """
        tool_labels = np.array([self.label_to_tool(label) for label in raw_labels])
        
        # Track distribution
        unique_tools, counts = np.unique(tool_labels, return_counts=True)
        self.tool_distribution = dict(zip(unique_tools, counts))
        
        # Per-device statistics
        if device_ids is not None:
            self.device_tool_distribution = {}
            for device_id in np.unique(device_ids):
                device_mask = device_ids == device_id
                device_tools = tool_labels[device_mask]
                device_unique, device_counts = np.unique(device_tools, return_counts=True)
                self.device_tool_distribution[device_id] = dict(zip(device_unique, device_counts))
        
        return tool_labels
    
    def get_tool_distribution(self) -> Dict[int, int]:
        """
        Get distribution of tool selections.
        
        Returns:
            Dictionary mapping tool_id -> count
        """
        return self.tool_distribution.copy()
    
    def get_device_tool_distribution(self, device_id: int = None) -> Dict[int, int]:
        """
        Get tool distribution for a specific device.
        
        Args:
            device_id: Device to query (None for all)
        
        Returns:
            Dictionary mapping tool_id -> count
        """
        if device_id is None:
            return self.device_tool_distribution.copy()
        return self.device_tool_distribution.get(device_id, {})
    
    def get_tool_weights(self) -> np.ndarray:
        """
        Get class weights for tool labels to handle imbalance.
        
        Returns:
            Array of weights for each tool (N_TOOLS,)
        """
        if not self.tool_distribution:
            raise ValueError("No tool labels generated yet")
        
        total = sum(self.tool_distribution.values())
        weights = np.zeros(self.NUM_TOOLS)
        
        for tool_id in range(self.NUM_TOOLS):
            count = self.tool_distribution.get(tool_id, 0)
            if count > 0:
                weights[tool_id] = total / (self.NUM_TOOLS * count)
            else:
                weights[tool_id] = 1.0 / self.NUM_TOOLS  # Default weight for unused tools
        
        return weights / weights.sum()  # Normalize
    
    def print_distribution(self) -> None:
        """Print tool label distribution."""
        if not self.tool_distribution:
            print("No tool labels generated yet")
            return
        
        total = sum(self.tool_distribution.values())
        print("\nTool Distribution:")
        print("-" * 40)
        for tool_id in sorted(self.tool_distribution.keys()):
            count = self.tool_distribution[tool_id]
            pct = 100 * count / total
            tool_name = self.TOOLS.get(tool_id, f"Unknown({tool_id})")
            print(f"  {tool_name:20s}: {count:6d} ({pct:5.1f}%)")
        print("-" * 40)
        
        # Per-device
        if self.device_tool_distribution:
            print("\nPer-Device Distribution:")
            for device_id in sorted(self.device_tool_distribution.keys()):
                dist = self.device_tool_distribution[device_id]
                print(f"  Device {device_id}: {dict(sorted(dist.items()))}")


def generate_tool_labels_for_data(
    raw_labels: np.ndarray,
    device_ids: np.ndarray = None,
    verbose: bool = True,
) -> np.ndarray:
    """
    Main function to generate tool labels.
    
    Args:
        raw_labels: Raw dataset labels
        device_ids: Optional device IDs
        verbose: Whether to print statistics
    
    Returns:
        Tool selection labels
    
    Example:
        >>> y_tools = generate_tool_labels_for_data(y_train)
        >>> print(f"Tools: {np.unique(y_tools)}")
    """
    generator = ToolLabelGenerator()
    tool_labels = generator.generate_tool_labels(raw_labels, device_ids)
    
    if verbose:
        generator.print_distribution()
    
    return tool_labels


def save_tool_labels(
    tool_labels: np.ndarray,
    output_path: str = None,
) -> None:
    """
    Save tool labels to file for caching.
    
    Args:
        tool_labels: Tool selection labels
        output_path: Where to save (default: data/processed/tool_labels.npy)
    """
    if output_path is None:
        output_path = Path(config.data_processed_path) / "tool_labels.npy"
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    np.save(output_path, tool_labels)
    print(f"Tool labels saved to {output_path}")


def load_tool_labels(input_path: str = None) -> np.ndarray:
    """
    Load tool labels from file.
    
    Args:
        input_path: Where to load from (default: data/processed/tool_labels.npy)
    
    Returns:
        Tool selection labels
    """
    if input_path is None:
        input_path = Path(config.data_processed_path) / "tool_labels.npy"
    
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Tool labels not found at {input_path}")
    
    return np.load(input_path)
