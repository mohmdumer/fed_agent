"""
Module defining PyTorch Datasets and DataLoaders for per-device federated learning.
Loads the client splits created from data/splits/<client_id>/ and maps labels consistently.
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SPLITS_DIR = str(_PROJECT_ROOT / 'data' / 'Splits' / 'by_device')

class DeviceDataset(Dataset):
    """PyTorch Dataset for a single device split."""
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]

def _discover_global_label_mapping(splits_dir: Path, label_candidates: List[str]) -> Dict[str, int]:
    """Helper to find all unique labels across all train sets for consistent integer mapping."""
    unique_labels = set()
    for train_file in splits_dir.rglob('train.csv'):
        df = pd.read_csv(train_file, nrows=1) # peek for specific label col
        label_col = next((c for c in df.columns if c in label_candidates), None)
        if label_col:
            # read efficiently
            labels = pd.read_csv(train_file, usecols=[label_col])[label_col].unique()
            unique_labels.update(labels)
    
    mapping = {lbl: idx for idx, lbl in enumerate(sorted(unique_labels))}
    logging.info(f"Global label mapping discovered: {mapping}")
    return mapping

def get_client_dataloaders(
    client_id: str, 
    splits_dir: str = None, 
    batch_size: int = 32,
    label_mapping: Optional[Dict[str, int]] = None,
    label_candidates: List[str] = None,
    max_train_rows: int = None,
    max_test_rows: int = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Loads train, val, and test dataloaders for a given client_id."""
    if splits_dir is None:
        splits_dir = _DEFAULT_SPLITS_DIR
    if label_candidates is None:
        label_candidates = ['label', 'class', 'target', 'attack']
        
    client_dir = Path(splits_dir) / client_id
    if not client_dir.exists():
        raise FileNotFoundError(f"Splits directory not found for client {client_id}")

    loaders = []
    for split in ['train.csv', 'val.csv', 'test.csv']:
        file_path = client_dir / split
        if not file_path.exists():
             raise FileNotFoundError(f"Missing {split} for {client_id}")
        
        # Determine row limit for this split
        if split == 'train.csv':
            nrows = max_train_rows
        else:
            nrows = max_test_rows
            
        df = pd.read_csv(file_path, nrows=nrows)
        label_col = next((col for col in df.columns if col in label_candidates), None)
        
        if label_col is None:
             raise ValueError(f"No label column found in {file_path}")
             
        features = df.drop(columns=[label_col]).values
        labels_raw = df[label_col].values
        
        if label_mapping is not None:
             # apply mapping, fallback to -1 if unknown
             labels_raw = np.array([label_mapping.get(lbl, -1) for lbl in labels_raw])
             
        dataset = DeviceDataset(features, labels_raw)
        
        # shuffle train only
        loader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=(split == 'train.csv'),
            drop_last=False
        )
        loaders.append(loader)
        
    return tuple(loaders) # (train, val, test)

def get_num_features(splits_dir: str = None, label_candidates: List[str] = None) -> int:
    """Helper to detect feature count directly from the first found data split."""
    if splits_dir is None:
        splits_dir = _DEFAULT_SPLITS_DIR
    if label_candidates is None:
        label_candidates = ['label', 'class', 'target', 'attack']
        
    splits_path = Path(splits_dir)
    train_file = next(splits_path.rglob('train.csv'), None)
    if train_file is None:
        return 0
    
    df = pd.read_csv(train_file, nrows=1)
    label_col = next((c for c in df.columns if c in label_candidates), None)
    return len(df.columns) - (1 if label_col else 0)

def load_all_client_splits(splits_dir: str = None) -> List[str]:
    """Returns a list of all client_ids available in the splits directory."""
    if splits_dir is None:
        splits_dir = _DEFAULT_SPLITS_DIR
    splits_path = Path(splits_dir)
    if not splits_path.exists():
        return []
        
    # Any directory in splits_path represents a client
    clients = [d.name for d in splits_path.iterdir() if d.is_dir()]
    return clients
