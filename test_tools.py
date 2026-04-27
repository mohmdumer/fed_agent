import sys
import os
import numpy as np
import pandas as pd
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.stats_tool import StatsAnalyzerTool
from tools.anomaly_tool import AnomalyDetectorTool
from tools.classifier_tool import ClassifierTool
from tools.api_tool import APITool
from preprocessing.generate_tool_labels import ToolLabelGenerator

def check_tool_labels():
    print("--- Tool Label Correctness ---")
    gen = ToolLabelGenerator()
    # Mocking some labels (0: benign, 1: anomaly, 2: attack1, 3: attack2)
    raw_labels = np.array([0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 5])
    tool_labels = gen.generate_tool_labels(raw_labels)
    df = pd.DataFrame({'raw': raw_labels, 'tool_label': tool_labels})
    print(df['tool_label'].value_counts())
    
    counts = df['tool_label'].value_counts()
    if len(counts) == 1:
        print("[FAIL] Red flag: Only one tool dominating")
    else:
        print("[PASS] Distribution makes sense")

def test_tools():
    print("\n--- PHASE 2: TOOL TESTING ---")
    # Generate mock data: 20 samples, 115 features
    X = np.random.rand(20, 115)
    y = np.random.randint(0, 4, size=(20,))
    
    # 1. Stats Tool
    print("\n[Stats Tool]")
    stats_tool = StatsAnalyzerTool()
    stats_tool.train(X, y)
    preds = stats_tool.predict(X)
    print("Predictions:", preds)
    if hasattr(stats_tool, 'predict_with_confidence'):
        p, c = stats_tool.predict_with_confidence(X)
        print("Confidence:", c)
    
    # 2. Anomaly Tool
    print("\n[Anomaly Tool]")
    anomaly_tool = AnomalyDetectorTool()
    anomaly_tool.train(X, y)
    preds = anomaly_tool.predict(X)
    print("Predictions (binary):", preds)
    
    # 3. Classifier Tool
    print("\n[Classifier Tool]")
    classifier_tool = ClassifierTool()
    classifier_tool.train(X, y)
    preds = classifier_tool.predict(X)
    print("Predictions (classes):", preds)
    
    # 4. API Tool
    print("\n[API Tool]")
    api_tool = APITool()
    api_tool.train(X, y)
    preds = api_tool.predict(X)
    print("Predictions:", preds)
    print("Structured response stats:", api_tool.get_stats())

if __name__ == "__main__":
    check_tool_labels()
    test_tools()
