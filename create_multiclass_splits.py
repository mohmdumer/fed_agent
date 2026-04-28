"""
Create multi-class stratified splits for federated learning.
Combines benign, gafgyt, and mirai samples into each client with proper train/test separation.
Uses sampling to avoid memory issues.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.model_selection import train_test_split

def create_multiclass_splits(output_dir='data/splits/multiclass', n_clients=9, sample_per_file=1000):
    """
    Load sample of raw data files, combine by class, and distribute to clients with stratification.
    """
    raw_dir = Path(__file__).parent / 'nbaiot-dataset'
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Group files by class
    benign_files = sorted([f for f in raw_dir.glob('*.benign.csv')])
    gafgyt_files = sorted([f for f in raw_dir.glob('*.gafgyt.*.csv')])
    mirai_files = sorted([f for f in raw_dir.glob('*.mirai.*.csv')])
    
    print(f"Found {len(benign_files)} benign files")
    print(f"Found {len(gafgyt_files)} gafgyt files")
    print(f"Found {len(mirai_files)} mirai files")
    
    # Load samples from all data
    print(f"\nLoading {sample_per_file} samples per file...")
    benign_dfs = [pd.read_csv(f, nrows=sample_per_file) for f in benign_files]
    gafgyt_dfs = [pd.read_csv(f, nrows=sample_per_file) for f in gafgyt_files]
    mirai_dfs = [pd.read_csv(f, nrows=sample_per_file) for f in mirai_files]
    
    # Combine by class
    benign_data = pd.concat(benign_dfs, ignore_index=True)
    gafgyt_data = pd.concat(gafgyt_dfs, ignore_index=True)
    mirai_data = pd.concat(mirai_dfs, ignore_index=True)
    
    print(f"Benign samples: {len(benign_data)}")
    print(f"Gafgyt samples: {len(gafgyt_data)}")
    print(f"Mirai samples: {len(mirai_data)}")
    
    # Add class labels
    benign_data['label'] = 0
    gafgyt_data['label'] = 1
    mirai_data['label'] = 2
    
    # Sample to balance classes
    min_size = min(len(benign_data), len(gafgyt_data), len(mirai_data))
    print(f"\nBalancing to {min_size} samples per class")
    
    benign_data = benign_data.sample(n=min_size, random_state=42).reset_index(drop=True)
    gafgyt_data = gafgyt_data.sample(n=min_size, random_state=42).reset_index(drop=True)
    mirai_data = mirai_data.sample(n=min_size, random_state=42).reset_index(drop=True)
    
    # Combine all data
    all_data = pd.concat([benign_data, gafgyt_data, mirai_data], ignore_index=True)
    print(f"\nTotal samples: {len(all_data)}")
    print(f"Label distribution: {dict(all_data['label'].value_counts().sort_index())}")
    
    # Stratified train/test split
    train_data, test_data = train_test_split(
        all_data,
        test_size=0.2,
        random_state=42,
        stratify=all_data['label']
    )
    
    print(f"Train samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    
    # Distribute to clients (non-IID with Dirichlet)
    np.random.seed(42)
    n_classes = 3
    alpha = 0.5
    
    # Separate by class for Dirichlet distribution
    class_data = {}
    for class_id in range(n_classes):
        mask = train_data['label'] == class_id
        class_data[class_id] = train_data[mask].reset_index(drop=True)
    
    # Assign to clients using Dirichlet distribution
    client_data = {i: [] for i in range(n_clients)}
    
    for class_id in range(n_classes):
        proportions = np.random.dirichlet([alpha] * n_clients)
        class_size = len(class_data[class_id])
        start_idx = 0
        
        for client_id in range(n_clients):
            n_samples = int(proportions[client_id] * class_size)
            if client_id == n_clients - 1:
                n_samples = class_size - start_idx
            
            if n_samples > 0:
                end_idx = start_idx + n_samples
                client_data[client_id].append(class_data[class_id].iloc[start_idx:end_idx])
                start_idx = end_idx
    
    # Create client directories and save data
    print("\nSaving client splits...")
    for client_id in range(n_clients):
        client_dir = output_path / f'client_{client_id + 1}'
        client_dir.mkdir(parents=True, exist_ok=True)
        
        if client_data[client_id]:
            client_train = pd.concat(client_data[client_id], ignore_index=True)
            
            if len(client_train) > 1:
                val_ratio = 0.2
                # Try stratified split, fall back to random if not enough samples
                try:
                    client_train_split, client_val = train_test_split(
                        client_train,
                        test_size=val_ratio,
                        random_state=42,
                        stratify=client_train['label']
                    )
                except ValueError:
                    # Fall back to random split if stratification fails
                    client_train_split, client_val = train_test_split(
                        client_train,
                        test_size=val_ratio,
                        random_state=42,
                        stratify=None
                    )
                
                # Sample test data
                test_labels = client_train['label'].unique()
                client_test = test_data[test_data['label'].isin(test_labels)].sample(
                    n=min(500, len(test_data[test_data['label'].isin(test_labels)])),
                    random_state=42
                ).reset_index(drop=True)
                
                client_train_split.to_csv(client_dir / 'train.csv', index=False)
                client_val.to_csv(client_dir / 'val.csv', index=False)
                client_test.to_csv(client_dir / 'test.csv', index=False)
                
                print(f"Client {client_id + 1}: Train={len(client_train_split)}, Val={len(client_val)}, Test={len(client_test)}")
                print(f"  Labels: {dict(client_train_split['label'].value_counts().sort_index())}")

if __name__ == '__main__':
    create_multiclass_splits()
