"""
Full-Dataset Split Generator

Purpose:
--------
Generate federated client splits from the COMPLETE N-BaIoT dataset (~4.8M samples).
Uses a file-level distribution approach to avoid memory issues.

Key Features:
- Streams files to avoid loading 7GB at once
- Distributes files across clients for non-IID effect
- Loads only necessary data per client
- Progressively writes to disk

Usage:
------
python create_full_dataset_splits.py
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import sys


def get_data_files(raw_dir: Path) -> dict:
    """
    Organize data files by class.
    
    Returns:
        Dictionary with label -> list of file paths
    """
    all_files = sorted(raw_dir.glob("*.csv"))
    
    files_by_class = {0: [], 1: [], 2: []}
    
    for csv_file in all_files:
        filename = csv_file.name.lower()
        
        if 'benign' in filename:
            files_by_class[0].append(csv_file)
        elif 'gafgyt' in filename:
            files_by_class[1].append(csv_file)
        elif 'mirai' in filename:
            files_by_class[2].append(csv_file)
    
    return files_by_class


def distribute_files_to_clients(files_by_class: dict, num_clients: int = 9) -> dict:
    """
    Distribute files to clients ensuring each client gets at least some data.
    
    Args:
        files_by_class: Files organized by class
        num_clients: Number of clients
    
    Returns:
        Dictionary mapping client_id -> list of file paths
    """
    print("Distributing files to clients...\n")
    
    np.random.seed(42)
    
    client_files = {i: [] for i in range(num_clients)}
    
    # For each class, distribute files across clients
    for label in [0, 1, 2]:
        files = files_by_class[label]
        np.random.shuffle(files)
        
        # Ensure balanced distribution: each client gets at least 1 file per class (if available)
        # Then distribute remaining files with Dirichlet
        min_per_client = max(1, len(files) // num_clients)
        
        label_name = {0: 'Benign', 1: 'Gafgyt', 2: 'Mirai'}[label]
        print(f"{label_name} files distribution ({len(files)} total):")
        
        # First pass: give each client at least min_per_client files
        file_idx = 0
        for client_id in range(num_clients):
            for _ in range(min_per_client):
                if file_idx < len(files):
                    client_files[client_id].append(files[file_idx])
                    file_idx += 1
        
        # Second pass: distribute remaining files with Dirichlet
        remaining_files = files[file_idx:]
        if remaining_files:
            proportions = np.random.dirichlet([0.5] * num_clients)
            split_points = np.cumsum(proportions * len(remaining_files)).astype(int)
            
            for client_id in range(num_clients):
                start = split_points[client_id - 1] if client_id > 0 else 0
                end = split_points[client_id]
                client_files[client_id].extend(remaining_files[start:end])
        
        # Print distribution
        for client_id in range(num_clients):
            num_files = len([f for f in client_files[client_id] 
                            if label_name.lower() in f.name.lower()])
            if num_files > 0:
                print(f"  Client {client_id + 1}: {num_files} files")
        print()
    
    return client_files


def load_and_split_client_files(
    client_files: list,
    output_dir: Path,
    client_id: int,
    sample_per_file: int = None,
) -> None:
    """
    Load files for a client, combine, split, and save.
    
    Args:
        client_files: List of file paths for this client
        output_dir: Output directory for this client
        client_id: Client ID (for progress tracking)
        sample_per_file: Max samples to load per file (None for full data)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load all files for this client
    dfs = []
    for file_path in client_files:
        try:
            # Removed nrows limit to load full data
            df = pd.read_csv(file_path, nrows=sample_per_file)
            
            # Determine label
            filename = file_path.name.lower()
            if 'benign' in filename:
                label = 0
            elif 'gafgyt' in filename:
                label = 1
            elif 'mirai' in filename:
                label = 2
            else:
                continue
            
            df = pd.concat([df, pd.Series(label, index=df.index, name='label', dtype=np.float32)], axis=1)
            dfs.append(df)
        except Exception as e:
            print(f"  WARNING: Could not load {file_path.name}: {e}")
            continue
    
    if not dfs:
        print(f"  ERROR: Client {client_id} has no data files")
        return
    
    # Combine
    client_df = pd.concat(dfs, ignore_index=True)
    X = client_df.drop(columns=['label']).values.astype(np.float32)
    y = client_df['label'].values
    
    # Stratified split: 70% train, 15% val, 15% test
    # Using a smaller sample for the local split if memory is tight, 
    # but for "Full" we try to keep it all.
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp  # 15% of remaining
    )
    
    # Get feature names
    feature_cols = [f'f_{i}' for i in range(X.shape[1])]
    
    # Save train
    train_df = pd.DataFrame(X_train, columns=feature_cols)
    train_df['label'] = y_train
    train_df.to_csv(output_dir / 'train.csv', index=False)
    
    # Save val
    val_df = pd.DataFrame(X_val, columns=feature_cols)
    val_df['label'] = y_val
    val_df.to_csv(output_dir / 'val.csv', index=False)
    
    # Save test
    test_df = pd.DataFrame(X_test, columns=feature_cols)
    test_df['label'] = y_test
    test_df.to_csv(output_dir / 'test.csv', index=False)
    
    print(f"  Client {client_id}: train={len(X_train):7,d}, val={len(X_val):7,d}, test={len(X_test):7,d}")


def main():
    """Main execution."""
    print("\n" + "="*70)
    print("FULL-DATASET SPLIT GENERATOR (Total Data Mode)")
    print("="*70 + "\n")
    
    # Paths
    base_dir = Path(__file__).parent
    raw_dir = base_dir / "nbaiot-dataset"
    
    if not raw_dir.exists():
        print(f"ERROR: Raw data directory not found: {raw_dir}")
        sys.exit(1)
    
    # Get files organized by class
    files_by_class = get_data_files(raw_dir)
    
    print("Files per class:")
    for label, files in files_by_class.items():
        label_name = {0: 'Benign', 1: 'Gafgyt', 2: 'Mirai'}[label]
        print(f"  {label_name}: {len(files)} files")
    print()
    
    # Distribute files to clients
    client_files = distribute_files_to_clients(files_by_class, num_clients=9)
    
    # Create splits directory
    splits_dir = base_dir / "data/splits/full_dataset"
    if splits_dir.exists():
        import shutil
        print(f"Cleaning existing splits in {splits_dir}...")
        shutil.rmtree(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each client
    print("Creating train/val/test splits per client (loading full CSVs)...\n")
    for client_id in range(9):
        client_dir = splits_dir / f"client_{client_id + 1}"
        load_and_split_client_files(
            client_files[client_id],
            client_dir,
            client_id + 1,
            sample_per_file=None,
        )
    
    print()
    print("="*70)
    print("FULL-DATASET SPLIT GENERATION COMPLETE")
    print("="*70)
    print(f"\nDataset: ~4.8M samples (file-distributed), 3 classes, 9 clients (non-IID)")
    print(f"Location: {splits_dir}/")
    print("\nNext steps:")
    print("  1. Run with full dataset:")
    print("     python main.py --dataset full_dataset")
    print()


if __name__ == "__main__":
    main()
