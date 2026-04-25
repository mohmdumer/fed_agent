"""
Data Loading Module for N-BaIoT Dataset

Purpose:
--------
Load N-BaIoT network traffic dataset for IoT devices. Provides functionality to
load real data if available, or generate synthetic N-BaIoT-like data for testing.

Features:
---------
- Load N-BaIoT dataset from CSV
- Generate synthetic dataset for development
- Return data in standardized format
- Handle missing files gracefully
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any
from config import config


def load_nbaiot_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load N-BaIoT dataset or generate synthetic data.
    
    The N-BaIoT dataset contains network traffic features from IoT devices
    with three classes: normal, anomaly, and various attack types.
    
    Returns:
        Tuple of (features, labels, device_ids):
            - features: shape (N, 115) - network traffic features
            - labels: shape (N,) - class labels (0=normal, 1=anomaly, 2+=attacks)
            - device_ids: shape (N,) - device ID for each sample
    
    Example:
        >>> X, y, device_ids = load_nbaiot_dataset()
        >>> print(X.shape)  # (num_samples, 115)
        >>> print(y.unique())  # [0, 1, 2, 3, ...]
    """
    # Try to load from individual CSV files in data/raw/
    raw_path = Path(config.data_raw_path)
    csv_files = list(raw_path.glob("*.csv"))
    csv_files = [f for f in csv_files if not f.name.startswith(("data_", "device_", "features"))]
    
    if csv_files:
        return _load_real_dataset_from_csvs(raw_path, csv_files)
    
    # Fallback to single CSV if it exists
    data_path = Path(config.data_raw_path) / "N-BaIoT.csv"
    if data_path.exists():
        return _load_real_dataset(data_path)
    
    return _generate_synthetic_dataset()


def _load_real_dataset(data_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load real N-BaIoT dataset from CSV file.
    
    Expected CSV format:
    - First column: device_id
    - Middle columns: 115 feature columns
    - Last column: label
    
    Args:
        data_path: Path to CSV file
    
    Returns:
        Tuple of (features, labels, device_ids)
    """
    print(f"Loading N-BaIoT dataset from {data_path}")
    
    # Load CSV
    df = pd.read_csv(data_path)
    
    # Extract device IDs (first column)
    device_ids = df.iloc[:, 0].values
    
    # Extract features (columns 1 to 116)
    features = df.iloc[:, 1:116].values.astype(np.float32)
    
    # Extract labels (last column)
    labels = df.iloc[:, -1].values
    
    # Convert string labels to integers if needed
    if labels.dtype == object:
        unique_labels = np.unique(labels)
        label_map = {label: idx for idx, label in enumerate(unique_labels)}
        labels = np.array([label_map[label] for label in labels])
    
    labels = labels.astype(np.int64)
    device_ids = device_ids.astype(np.int64)
    
    print(f"  Loaded {len(features)} samples with {features.shape[1]} features")
    print(f"  Device IDs: {np.unique(device_ids)}")
    print(f"  Label distribution: {np.bincount(labels)}")
    
    return features, labels, device_ids


def _load_real_dataset_from_csvs(raw_path: Path, csv_files: list) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load N-BaIoT dataset from multiple CSV files organized by device and attack type.
    
    Expected structure:
    - Files named like: {device_id}.{attack_type}.csv or {device_id}.benign.csv
    - Each CSV has 115 feature columns
    
    Args:
        raw_path: Path to raw data directory
        csv_files: List of CSV file paths
    
    Returns:
        Tuple of (features, labels, device_ids)
    """
    print(f"\nLoading N-BaIoT dataset from {len(csv_files)} CSV files...")
    
    all_features = []
    all_labels = []
    all_device_ids = []
    
    # Label mapping
    label_map = {
        'benign': 0,
        'gafgyt': 1,
        'mirai': 2,
    }
    
    for csv_file in sorted(csv_files):
        filename = csv_file.name
        
        # Parse filename: {device_id}.{attack_type}.csv
        parts = filename.replace('.csv', '').split('.')
        device_id = int(parts[0])
        attack_type = parts[1]
        
        # Get label
        if 'benign' in attack_type:
            label = label_map['benign']
        elif 'gafgyt' in attack_type:
            label = label_map['gafgyt']
        elif 'mirai' in attack_type:
            label = label_map['mirai']
        else:
            label = 1  # Default to anomaly
        
        try:
            # Load CSV
            df = pd.read_csv(csv_file)
            
            # Get features (all numeric columns)
            features = df.iloc[:, :].values.astype(np.float32)
            
            # Handle NaN values
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Only take first 115 features if more exist
            if features.shape[1] > 115:
                features = features[:, :115]
            
            # Pad if fewer than 115 features
            if features.shape[1] < 115:
                padding = np.zeros((features.shape[0], 115 - features.shape[1]))
                features = np.hstack([features, padding])
            
            num_samples = len(features)
            
            all_features.append(features)
            all_labels.extend([label] * num_samples)
            all_device_ids.extend([device_id] * num_samples)
            
            print(f"  {filename}: {num_samples} samples, device={device_id}, label={label}")
        
        except Exception as e:
            print(f"  Warning: Could not load {filename}: {e}")
            continue
    
    if not all_features:
        print("  No valid CSV files found, falling back to synthetic data")
        return _generate_synthetic_dataset()
    
    # Combine all data
    features = np.vstack(all_features).astype(np.float32)
    labels = np.array(all_labels, dtype=np.int64)
    device_ids = np.array(all_device_ids, dtype=np.int64)
    
    print(f"\nDataset Summary:")
    print(f"  Total samples: {len(features)}")
    print(f"  Features per sample: {features.shape[1]}")
    print(f"  Devices: {np.unique(device_ids)}")
    print(f"  Label distribution: {np.bincount(labels)}")
    
    return features, labels, device_ids


def _generate_synthetic_dataset(
    num_samples: int = 10000,
    num_features: int = 115,
    num_devices: int = 5,
    num_classes: int = 4,
    random_state: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic N-BaIoT-like dataset for testing and development.
    
    Creates a dataset with characteristics similar to N-BaIoT:
    - Multiple features representing network traffic properties
    - Imbalanced class distribution (normal > anomaly > attacks)
    - Data from multiple IoT devices
    
    Args:
        num_samples: Total number of samples to generate
        num_features: Number of features (default 115 for N-BaIoT)
        num_devices: Number of IoT devices
        num_classes: Number of classes
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (features, labels, device_ids)
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    print(f"Generating synthetic N-BaIoT-like dataset:")
    print(f"  Samples: {num_samples}, Features: {num_features}, Devices: {num_devices}")
    
    # Generate features from different distributions per class
    features_list = []
    labels_list = []
    device_ids_list = []
    
    # Class distribution: normal (60%), anomaly (20%), attacks (20%)
    class_sizes = [
        int(num_samples * 0.60),  # normal
        int(num_samples * 0.20),  # anomaly
        int(num_samples * 0.10),  # attack1
        int(num_samples * 0.10),  # attack2
    ]
    
    # Ensure we have exactly num_samples
    class_sizes[-1] += num_samples - sum(class_sizes)
    
    for class_idx, class_size in enumerate(class_sizes):
        # Generate features with class-specific distribution
        if class_idx == 0:  # Normal traffic
            class_features = np.random.normal(loc=100, scale=20, size=(class_size, num_features))
        elif class_idx == 1:  # Anomaly
            class_features = np.random.normal(loc=150, scale=40, size=(class_size, num_features))
        else:  # Attacks
            class_features = np.random.normal(loc=200, scale=50, size=(class_size, num_features))
        
        # Clip to realistic range
        class_features = np.clip(class_features, 0, 500)
        class_features = class_features.astype(np.float32)
        
        features_list.append(class_features)
        labels_list.extend([class_idx] * class_size)
        
        # Distribute samples across devices
        device_assignment = np.random.randint(0, num_devices, class_size)
        device_ids_list.extend(device_assignment)
    
    features = np.vstack(features_list)
    labels = np.array(labels_list)
    device_ids = np.array(device_ids_list)
    
    # Shuffle
    shuffle_idx = np.random.permutation(len(features))
    features = features[shuffle_idx]
    labels = labels[shuffle_idx]
    device_ids = device_ids[shuffle_idx]
    
    print(f"  Generated {len(features)} samples")
    print(f"  Device IDs: {np.unique(device_ids)}")
    print(f"  Label distribution: {np.bincount(labels)}")
    
    return features, labels, device_ids


def save_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    device_ids: np.ndarray,
    output_path: str = None,
) -> None:
    """
    Save dataset to CSV for caching.
    
    Args:
        features: Feature matrix
        labels: Label vector
        device_ids: Device ID vector
        output_path: Where to save (default: data/raw/N-BaIoT.csv)
    """
    if output_path is None:
        output_path = Path(config.data_raw_path) / "N-BaIoT.csv"
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create DataFrame
    data_dict = {}
    data_dict["device_id"] = device_ids
    
    for i in range(features.shape[1]):
        data_dict[f"feature_{i}"] = features[:, i]
    
    data_dict["label"] = labels
    
    df = pd.DataFrame(data_dict)
    df.to_csv(output_path, index=False)
    
    print(f"Dataset saved to {output_path}")


def get_dataset_info() -> Dict[str, Any]:
    """
    Get information about available dataset.
    
    Returns:
        Dictionary with dataset metadata
    """
    data_path = Path(config.data_raw_path) / "N-BaIoT.csv"
    
    if data_path.exists():
        df = pd.read_csv(data_path)
        return {
            "source": "Real N-BaIoT",
            "num_samples": len(df),
            "num_features": df.shape[1] - 2,  # Excluding device_id and label
            "file_size_mb": data_path.stat().st_size / 1e6,
        }
    else:
        return {
            "source": "Synthetic (N-BaIoT-like)",
            "note": "Place N-BaIoT.csv in data/raw/ to use real dataset",
        }
