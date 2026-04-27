"""Retrain all tools using chunked data from splits to produce lightweight pickles."""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from pathlib import Path
from config import config

def load_subset(max_rows_per_client=5000):
    """Load a balanced subset from all client train sets."""
    splits_dir = Path(__file__).parent / "data" / "Splits" / "by_device"
    X_all, y_all = [], []
    for client_dir in sorted(splits_dir.iterdir()):
        train_path = client_dir / "train.csv"
        if not train_path.exists():
            continue
        df = pd.read_csv(train_path, nrows=max_rows_per_client)
        X_all.append(df.drop(columns=['label']).values.astype(np.float32))
        y_all.append(df['label'].values)
        print(f"Loaded {len(df)} rows from {client_dir.name}")
    return np.vstack(X_all), np.concatenate(y_all)

def main():
    print("Loading representative subset from all clients...")
    X_train, y_train = load_subset(max_rows_per_client=5000)
    print(f"Total: {len(X_train)} samples, {X_train.shape[1]} features")
    
    from training.train_tools import train_and_save_tools
    results = train_and_save_tools(X_train, y_train, verbose=True)
    
    # Verify file sizes
    models_dir = Path(config.models_dir)
    for f in sorted(models_dir.glob("*.pkl")):
        size_mb = f.stat().st_size / (1024*1024)
        print(f"  {f.name}: {size_mb:.2f} MB")

if __name__ == "__main__":
    main()
