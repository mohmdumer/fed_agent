"""
Module for reviewing raw CSV files in the data/raw/ directory.
Recursively scans for CSVs, loads them, and logs basic metadata
(shape, columns, dtypes, missing values, duplicates, and label distribution).
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Dict, Any, List

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def review_csv_file(file_path: Path, label_col_candidates: List[str] = None) -> Dict[str, Any]:
    """Loads a single CSV safely and extracts metadata."""
    if label_col_candidates is None:
        label_col_candidates = ['label', 'class', 'target', 'attack']
        
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        logging.error(f"Failed to parse {file_path}: {e}")
        return {'file_name': file_path.name, 'status': 'failed', 'error': str(e)}

    # Infer client id from filename (e.g. client_1.csv -> client_1)
    client_id = file_path.stem
    label_col = next((col for col in df.columns if col.lower() in label_col_candidates), None)
    
    metadata = {
        'file_name': file_path.name,
        'client_id': client_id,
        'status': 'success',
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.astype(str).to_dict(),
        'missing_values': df.isna().sum().sum(),
        'duplicate_rows': df.duplicated().sum(),
        'has_label': bool(label_col)
    }

    if label_col:
        metadata['label_distribution'] = df[label_col].value_counts().to_dict()

    return metadata

def review_all_csvs(data_dir: str = 'data/raw/') -> pd.DataFrame:
    """Scans all CSVs in data_dir and returns a summary DataFrame."""
    raw_path = Path(data_dir)
    if not raw_path.exists():
        logging.error(f"Directory {data_dir} does not exist.")
        return pd.DataFrame()

    csv_files = list(raw_path.rglob('*.csv'))
    logging.info(f"Found {len(csv_files)} CSV files in {raw_path}.")
    
    results = []
    for file_path in csv_files:
        logging.info(f"Reviewing {file_path.name}...")
        meta = review_csv_file(file_path)
        results.append(meta)
        
        if meta['status'] == 'success':
            logging.info(f"  Shape: {meta['shape']}, Missing: {meta['missing_values']}, Duplicates: {meta['duplicate_rows']}")
            if meta['has_label']:
                logging.info(f"  Label Dist: {meta['label_distribution']}")

    summary_df = pd.DataFrame(results)
    return summary_df

if __name__ == '__main__':
    summary = review_all_csvs()
    if not summary.empty:
        print("\nSummary Table:")
        print(summary[['file_name', 'client_id', 'status', 'shape', 'missing_values', 'has_label']])
