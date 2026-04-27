import sys
import os
import pandas as pd
import numpy as np
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.iot_agent import IoTAgent
from config import config

def test_single_client_training():
    print("\n--- [Phase 4] Testing Single Client Local Training ---")
    
    # Load a small subset of client_1's data to test training logic without OOM
    client_id = 1
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base_dir, f"data/Splits/by_device/client_{client_id}/train.csv")
    
    if not os.path.exists(train_path):
        print(f"[ERROR] Cannot find {train_path}. Make sure preprocessing is complete.")
        return
        
    print(f"Loading a subset of data from {train_path}...")
    df = pd.read_csv(train_path, nrows=1000) # Only 1000 rows for quick test
    
    label_col = 'label'
    X_train = df.drop(columns=[label_col]).values.astype(np.float32)
    y_train = df[label_col].values
    
    print(f"Loaded {X_train.shape[0]} samples with {X_train.shape[1]} features.")
    
    # Initialize agent
    agent = IoTAgent(agent_id=client_id, num_features=X_train.shape[1])
    
    # Train local agent
    print(f"Training local agent {client_id} for 2 epochs...")
    train_results = agent.local_train(
        X_train, y_train,
        epochs=2,
        batch_size=32,
        verbose=True
    )
    
    if train_results and 'status' in train_results and train_results['status'] == 'trained':
        print("\n[PASS] Local training executes successfully")
        print(f"Final Train Accuracy: {train_results['final_train_accuracy']:.4f}")
    else:
        print("\n[FAIL] Local training failed or returned invalid results")

if __name__ == "__main__":
    test_single_client_training()
