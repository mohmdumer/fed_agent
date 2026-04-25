"""
Module for preprocessing all raw device CSVs.
Cleans column names, handles missing values, removes duplicates, 
scales numeric features, and preserves the device/client identity.
Files are saved independently to data/processed/.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from typing import List, Optional

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes column names (lowercase, strips spaces, special chars to underscores)."""
    df.columns = (
        df.columns.astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r'[^a-zA-Z0-9]+', '_', regex=True)
        .str.strip('_')
    )
    return df

def preprocess_device_csv(
    file_path: Path, 
    output_dir: Path, 
    label_candidates: List[str] = None
) -> Optional[Path]:
    """Preprocesses a single device CSV and saves to output_dir."""
    if label_candidates is None:
        label_candidates = ['label', 'class', 'target', 'attack']
        
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        logging.error(f"Failed to load {file_path} for preprocessing: {e}")
        return None

    # Step 1: Standardize column names
    df = clean_column_names(df)
    
    # Identify label column
    label_col = next((col for col in df.columns if col in label_candidates), None)
    if not label_col:
        logging.warning(f"No label column found in {file_path.name}. Proceeding without labels.")
    
    # Step 2: Remove duplicates
    initial_len = len(df)
    df.drop_duplicates(inplace=True)
    if len(df) < initial_len:
        logging.info(f"Removed {initial_len - len(df)} duplicate rows from {file_path.name}.")

    # Step 3: Handle missing values and types
    feature_cols = [c for c in df.columns if c != label_col]
    
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median() if not pd.isna(df[col].median()) else 0)
        else:
            # For categorical, impute with mode or "unknown", then convert to numeric representations later
            if df[col].isna().any():
                mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else "unknown"
                df[col] = df[col].fillna(mode_val)
            # Factorize simple categoricals to numeric to handle arbitrary text
            df[col] = pd.factorize(df[col])[0] 

    # Step 4: Scale numeric features
    scaler = StandardScaler()
    if len(feature_cols) > 0:
        df[feature_cols] = scaler.fit_transform(df[feature_cols])

    # Ensure feature columns are purely numeric
    if not all(pd.api.types.is_numeric_dtype(df[c]) for c in feature_cols):
        logging.error(f"Failed to convert all features to numeric in {file_path.name}")
        return None

    # Save processed file
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / file_path.name
    df.to_csv(out_file, index=False)
    logging.info(f"Successfully processed and saved {out_file}")
    
    return out_file

def preprocess_all(raw_dir: str = 'data/raw/', proc_dir: str = 'data/processed/'):
    """Preprocess all CSVs in raw_dir and save to proc_dir."""
    raw_path = Path(raw_dir)
    proc_path = Path(proc_dir)
    
    if not raw_path.exists():
        logging.error(f"Raw directory {raw_dir} does not exist.")
        return

    csv_files = list(raw_path.rglob('*.csv'))
    logging.info(f"Found {len(csv_files)} raw CSVs to preprocess.")

    for f in csv_files:
        preprocess_device_csv(f, proc_path)

if __name__ == '__main__':
    preprocess_all()
