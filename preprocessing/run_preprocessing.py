import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging
import gc

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def run_preprocessing_chunked():
    # Use project root directory for data storage
    project_root = Path(__file__).parent.parent
    base_dir = project_root / "data"
    raw_dir = project_root / "nbaiot-dataset"  # Point to existing dataset directory
    splits_dir = base_dir / "Splits"
    by_device_dir = splits_dir / "by_device"
    
    by_device_dir.mkdir(parents=True, exist_ok=True)
    
    label_map = {"benign": 0, "gafgyt": 1, "mirai": 2}
    chunk_size = 100000  # Process 100,000 rows at a time
    
    for device_id in range(1, 10):
        logging.info(f"=== Processing device {device_id} in CHUNKS ===")
        device_csvs = list(raw_dir.glob(f"{device_id}.*.csv"))
        
        if not device_csvs:
            logging.info(f"No CSVs found for device {device_id}.")
            continue
            
        client_dir = by_device_dir / f"client_{device_id}"
        client_dir.mkdir(parents=True, exist_ok=True)
        
        if (client_dir / "train.csv").exists() and (client_dir / "val.csv").exists() and (client_dir / "test.csv").exists():
            logging.info(f"Final files for device {device_id} already exist. Skipping.")
            continue
        
        temp_train = client_dir / "temp_train.csv"
        temp_val = client_dir / "temp_val.csv"
        temp_test = client_dir / "temp_test.csv"
        
        # Remove old temp files if they exist
        for f in [temp_train, temp_val, temp_test]:
            if f.exists(): f.unlink()
            
        scaler = StandardScaler()
        
        header_written = {'train': False, 'val': False, 'test': False}
        
        # --- PASS 1: Read chunks, clean, split, partial_fit scaler, save unscaled temp ---
        for csv_file in device_csvs:
            logging.info(f"  Reading {csv_file.name} in chunks...")
            parts = csv_file.name.split('.')
            if len(parts) >= 3:
                traffic_type = parts[1]
                if traffic_type not in label_map:
                    continue
                label = label_map[traffic_type]
            else:
                continue
            
            try:
                for chunk in pd.read_csv(csv_file, chunksize=chunk_size, dtype=np.float32):
                    # Add label using pd.concat to avoid DataFrame fragmentation
                    chunk = pd.concat([chunk, pd.Series(label, index=chunk.index, name='label', dtype=np.float32)], axis=1)
                    
                    # Clean chunk
                    chunk.replace([np.inf, -np.inf], np.nan, inplace=True)
                    chunk.dropna(inplace=True)
                    chunk.drop_duplicates(inplace=True)
                    
                    if len(chunk) < 10:
                        continue
                        
                    X = chunk.drop('label', axis=1)
                    y = chunk['label']
                    
                    try:
                        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
                        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
                    except ValueError:
                        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
                        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
                    
                    # Fit scaler ONLY on train data
                    scaler.partial_fit(X_train)
                    
                    # Save temporary unscaled splits
                    train_unscaled = pd.concat([X_train.copy(), pd.Series(y_train, name='label', dtype=np.float32)], axis=1)
                    train_unscaled.to_csv(temp_train, mode='a', index=False, header=not header_written['train'])
                    header_written['train'] = True
                    
                    val_unscaled = pd.concat([X_val.copy(), pd.Series(y_val, name='label', dtype=np.float32)], axis=1)
                    val_unscaled.to_csv(temp_val, mode='a', index=False, header=not header_written['val'])
                    header_written['val'] = True
                    
                    test_unscaled = pd.concat([X_test.copy(), pd.Series(y_test, name='label', dtype=np.float32)], axis=1)
                    test_unscaled.to_csv(temp_test, mode='a', index=False, header=not header_written['test'])
                    header_written['test'] = True
                    
            except Exception as e:
                logging.error(f"Failed processing {csv_file.name}: {e}")
                
        # --- PASS 2: Read temp unscaled splits, transform with final scaler, save final ---
        logging.info(f"  Scaling and writing final splits for device {device_id}...")
        
        split_files = {
            'train': (temp_train, client_dir / "train.csv"),
            'val': (temp_val, client_dir / "val.csv"),
            'test': (temp_test, client_dir / "test.csv")
        }
        
        for split_name, (temp_file, final_file) in split_files.items():
            if final_file.exists(): final_file.unlink()
            
            if not temp_file.exists():
                logging.warning(f"  Missing {split_name} temp file for device {device_id}.")
                continue
                
            header_written_final = False
            for chunk in pd.read_csv(temp_file, chunksize=chunk_size):
                X = chunk.drop('label', axis=1)
                y = chunk['label']
                
                X_scaled = scaler.transform(X)
                df_scaled = pd.DataFrame(X_scaled, columns=X.columns)
                df_scaled = pd.concat([df_scaled, pd.Series(y.values.astype(int), name='label')], axis=1)
                
                df_scaled.to_csv(final_file, mode='a', index=False, header=not header_written_final)
                header_written_final = True
            
            # Clean up temp file
            temp_file.unlink()
            
        logging.info(f"  Completed device {device_id}. Final files in {client_dir}")

if __name__ == "__main__":
    run_preprocessing_chunked()
