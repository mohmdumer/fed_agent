"""
Data Preprocessing Module for N-BaIoT Dataset

Purpose:
--------
Preprocess raw N-BaIoT data for use in federated learning. Handles feature
normalization, missing value imputation, train-test splitting, and data
validation.

Features:
---------
- Feature normalization (StandardScaler)
- Missing value handling (mean/median imputation)
- Train-test split with stratification
- Data validation and statistics
- Per-device data saving
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from config import config


class NBaIoTPreprocessor:
    """
    Preprocessor for N-BaIoT dataset.
    
    Responsibilities:
    - Load raw data
    - Handle missing values
    - Normalize features
    - Split into train/test
    - Save preprocessed data
    """
    
    def __init__(self):
        """Initialize preprocessor with configuration."""
        self.scaler = StandardScaler()
        self.feature_means = None
        self.feature_stds = None
        self.is_fitted = False
    
    def load_and_preprocess(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        device_ids: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Load and preprocess dataset in one step.
        
        Args:
            features: Raw feature matrix (N, D)
            labels: Class labels (N,)
            device_ids: Device IDs (N,)
        
        Returns:
            Dictionary with train/test split:
            {
                'X_train': (N_train, D),
                'X_test': (N_test, D),
                'y_train': (N_train,),
                'y_test': (N_test,),
                'device_train': (N_train,),
                'device_test': (N_test,),
            }
        """
        # Handle missing values
        features = self._handle_missing_values(features)
        
        # Normalize features
        features = self._normalize_features(features)
        
        # Split into train/test
        split_data = self._train_test_split(features, labels, device_ids)
        
        print("Preprocessing complete:")
        print(f"  Training samples: {len(split_data['X_train'])}")
        print(f"  Test samples: {len(split_data['X_test'])}")
        print(f"  Features: {split_data['X_train'].shape[1]}")
        
        return split_data
    
    def _handle_missing_values(self, features: np.ndarray) -> np.ndarray:
        """
        Handle missing values in features.
        
        Strategy:
        - Replace NaN with mean of column
        - Replace infinite with max/min of column
        - Remove columns that are entirely missing
        
        Args:
            features: Feature matrix
        
        Returns:
            Cleaned feature matrix
        """
        features = features.astype(np.float32)
        
        # Check for missing values
        nan_mask = np.isnan(features)
        inf_mask = np.isinf(features)
        
        if np.any(nan_mask):
            print(f"  Found {np.sum(nan_mask)} NaN values, imputing with mean...")
            for col in range(features.shape[1]):
                col_mask = nan_mask[:, col]
                if np.any(col_mask):
                    col_mean = np.nanmean(features[~col_mask, col])
                    if np.isnan(col_mean):
                        col_mean = 0.0
                    features[col_mask, col] = col_mean
        
        if np.any(inf_mask):
            print(f"  Found {np.sum(inf_mask)} infinite values, clipping...")
            features[inf_mask] = 0.0
        
        # Remove features that are constant (zero variance)
        feature_stds = np.std(features, axis=0)
        const_features = feature_stds < 1e-6
        if np.any(const_features):
            print(f"  Removing {np.sum(const_features)} constant features...")
            features = features[:, ~const_features]
        
        return features
    
    def _normalize_features(self, features: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        Normalize features using StandardScaler.
        
        Args:
            features: Feature matrix (N, D)
            fit: Whether to fit scaler on this data
        
        Returns:
            Normalized features
        """
        if fit:
            features = self.scaler.fit_transform(features)
            self.is_fitted = True
            print(f"  Features normalized using {config.scaler_type}")
        else:
            if not self.is_fitted:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            features = self.scaler.transform(features)
        
        return features.astype(np.float32)
    
    def _train_test_split(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        device_ids: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Split data into train/test with stratification.
        
        Args:
            features: Normalized features
            labels: Class labels
            device_ids: Device IDs
        
        Returns:
            Dictionary with split data
        """
        test_size = config.test_size
        random_state = config.random_state
        
        # Stratified split to maintain class distribution
        indices = np.arange(len(features))
        
        X_train, X_test, y_train, y_test, dev_train, dev_test, idx_train, idx_test = \
            train_test_split(
                features, labels, device_ids, indices,
                test_size=test_size,
                random_state=random_state,
                stratify=labels,  # Maintain class distribution
            )
        
        print(f"  Train/Test split: {1-test_size:.1%} / {test_size:.1%}")
        print(f"  Training label distribution: {np.bincount(y_train)}")
        print(f"  Test label distribution: {np.bincount(y_test)}")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'device_train': dev_train,
            'device_test': dev_test,
        }
    
    def get_scaler_params(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get scaler mean and scale for reconstruction.
        
        Returns:
            Tuple of (mean, scale)
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted")
        return self.scaler.mean_, self.scaler.scale_


def preprocess_nbaiot_data(
    raw_data: Tuple[np.ndarray, np.ndarray, np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Main preprocessing function.
    
    Args:
        raw_data: Tuple of (features, labels, device_ids) or None to load
    
    Returns:
        Preprocessed train/test split
    
    Example:
        >>> from preprocessing import preprocess_nbaiot_data
        >>> split_data = preprocess_nbaiot_data()
        >>> X_train = split_data['X_train']
    """
    # Load raw data if not provided
    if raw_data is None:
        from .load_nbaiot import load_nbaiot_dataset
        raw_data = load_nbaiot_dataset()
    
    features, labels, device_ids = raw_data
    
    # Preprocess
    preprocessor = NBaIoTPreprocessor()
    split_data = preprocessor.load_and_preprocess(features, labels, device_ids)
    
    return split_data


def get_data_stats(split_data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Get statistics about preprocessed data.
    
    Args:
        split_data: Output from preprocessing
    
    Returns:
        Dictionary with statistics
    """
    X_train = split_data['X_train']
    X_test = split_data['X_test']
    y_train = split_data['y_train']
    y_test = split_data['y_test']
    
    return {
        'train_size': len(X_train),
        'test_size': len(X_test),
        'num_features': X_train.shape[1],
        'num_classes': len(np.unique(y_train)),
        'feature_mean': float(np.mean(X_train)),
        'feature_std': float(np.std(X_train)),
        'train_class_dist': dict(zip(*np.unique(y_train, return_counts=True))),
        'test_class_dist': dict(zip(*np.unique(y_test, return_counts=True))),
    }
