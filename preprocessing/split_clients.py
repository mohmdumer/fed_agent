"""
Module to create strictly per-device train/validation/test splits.
Reads processed files from data/processed/, applies stratified split,
and saves sub-split files into data/splits/<client_id>/.
"""

import pandas as pd
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import List

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def create_client_splits(
    file_path: Path, 
    splits_dir: Path, 
    test_size: float = 0.20, 
    val_size: float = 0.10, 
    random_seed: int = 42,
    label_candidates: List[str] = None
):
    """Splits a single processed device CSV into train/val/test saving under splits_dir/<client_id>/."""
    if label_candidates is None:
        label_candidates = ['label', 'class', 'target', 'attack']
        
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        logging.error(f"Failed to load {file_path} for splitting: {e}")
        return

    client_id = file_path.stem
    client_split_dir = splits_dir / client_id
    client_split_dir.mkdir(parents=True, exist_ok=True)
    
    label_col = next((col for col in df.columns if col in label_candidates), None)
    
    # Calculate effective validation size out of the remaining data after test split
    # For a 70/10/20 split: test_size = 0.2. Remaining = 0.8
    # val_ratio_of_remaining = 0.10 / 0.80 = 0.125
    val_ratio_of_remaining = val_size / (1.0 - test_size)

    try:
        if label_col and df[label_col].nunique() > 1:
            # Stratified split based on label
            train_val_df, test_df = train_test_split(
                df, test_size=test_size, random_state=random_seed, stratify=df[label_col]
            )
            train_df, val_df = train_test_split(
                train_val_df, test_size=val_ratio_of_remaining, random_state=random_seed, stratify=train_val_df[label_col]
            )
        else:
            # Regular split if no label or only 1 class
            train_val_df, test_df = train_test_split(
                df, test_size=test_size, random_state=random_seed
            )
            train_df, val_df = train_test_split(
                train_val_df, test_size=val_ratio_of_remaining, random_state=random_seed
            )

        # Save files
        train_df.to_csv(client_split_dir / 'train.csv', index=False)
        val_df.to_csv(client_split_dir / 'val.csv', index=False)
        test_df.to_csv(client_split_dir / 'test.csv', index=False)
        
        logging.info(f"Split {client_id}: Train({len(train_df)}), Val({len(val_df)}), Test({len(test_df)}).")
    except Exception as e:
        logging.error(f"Failed to split data for {client_id}: {e}")

def create_all_splits(proc_dir: str = 'data/processed/', split_dir: str = 'data/splits/'):
    """Iterate over all processed CSVs and create splits."""
    proc_path = Path(proc_dir)
    splits_path = Path(split_dir)
    
    if not proc_path.exists():
        logging.error(f"Processed directory {proc_dir} does not exist.")
        return

    csv_files = list(proc_path.glob('*.csv'))
    logging.info(f"Found {len(csv_files)} processed CSVs to split.")

    for f in csv_files:
        create_client_splits(f, splits_path)

if __name__ == '__main__':
    create_all_splits()
