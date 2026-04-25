"""
Tool Training Module

Purpose:
--------
Train individual tools offline before agent training begins.
Ensures tools are ready for agents to use during FL training.

Features:
---------
- Train all 4 tools
- Save trained models
- Validation
- Error handling
"""

from typing import Dict, Any, Optional
import numpy as np
from pathlib import Path
from config import config
from tools import (
    StatsAnalyzerTool,
    AnomalyDetectorTool,
    ClassifierTool,
    APITool,
)


def train_and_save_tools(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray = None,
    y_test: np.ndarray = None,
    output_dir: str = None,
    verbose: bool = True,
) -> Dict[int, Dict[str, Any]]:
    """
    Train all tools and save to disk.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Optional test features for evaluation
        y_test: Optional test labels for evaluation
        output_dir: Where to save models (default: checkpoints/models)
        verbose: Whether to print progress
    
    Returns:
        Dictionary with training results for each tool
    
    Example:
        >>> results = train_and_save_tools(X_train, y_train)
        >>> print(results[0]['status'])  # 'trained'
    """
    if output_dir is None:
        output_dir = config.models_dir
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # Tool 0: Stats Analyzer
    if verbose:
        print("\n" + "="*60)
        print("Training Tool 0: Statistics Analyzer")
        print("="*60)
    
    stats_tool = StatsAnalyzerTool(tool_id=0)
    stats_results = stats_tool.train(X_train, y_train)
    
    if X_test is not None:
        eval_results = stats_tool.evaluate(X_test, y_test)
        stats_results.update(eval_results)
        if verbose:
            print(f"  Evaluation - Accuracy: {eval_results['accuracy']:.4f}, F1: {eval_results['f1_score']:.4f}")
    
    stats_tool.save(str(output_dir / "stats_tool.pkl"))
    results[0] = stats_results
    
    # Tool 1: Anomaly Detector
    if verbose:
        print("\n" + "="*60)
        print("Training Tool 1: Anomaly Detector (IsolationForest)")
        print("="*60)
    
    anomaly_tool = AnomalyDetectorTool(
        tool_id=1,
        contamination=config.anomaly_contamination,
        n_estimators=config.anomaly_n_estimators,
    )
    anomaly_results = anomaly_tool.train(X_train, y_train)
    
    if X_test is not None:
        eval_results = anomaly_tool.evaluate(X_test, y_test)
        anomaly_results.update(eval_results)
        if verbose:
            print(f"  Evaluation - Accuracy: {eval_results['accuracy']:.4f}, F1: {eval_results['f1_score']:.4f}")
    
    anomaly_tool.save(str(output_dir / "anomaly_tool.pkl"))
    results[1] = anomaly_results
    
    # Tool 2: Attack Classifier
    if verbose:
        print("\n" + "="*60)
        print("Training Tool 2: Attack Classifier (RandomForest)")
        print("="*60)
    
    classifier_tool = ClassifierTool(
        tool_id=2,
        n_estimators=config.classifier_n_estimators,
        max_depth=config.classifier_max_depth,
    )
    classifier_results = classifier_tool.train(X_train, y_train)
    
    if X_test is not None:
        eval_results = classifier_tool.evaluate(X_test, y_test)
        classifier_results.update(eval_results)
        if verbose:
            print(f"  Evaluation - Accuracy: {eval_results['accuracy']:.4f}, F1: {eval_results['f1_score']:.4f}")
    
    classifier_tool.save(str(output_dir / "classifier_tool.pkl"))
    results[2] = classifier_results
    
    # Tool 3: API Tool
    if verbose:
        print("\n" + "="*60)
        print("Training Tool 3: API Lookup Tool")
        print("="*60)
    
    api_tool = APITool(
        tool_id=3,
        cache_size=config.api_cache_size,
        timeout=config.api_timeout,
    )
    api_results = api_tool.train(X_train, y_train)
    
    if X_test is not None:
        eval_results = api_tool.evaluate(X_test, y_test)
        api_results.update(eval_results)
        if verbose:
            print(f"  Evaluation - Accuracy: {eval_results['accuracy']:.4f}, F1: {eval_results['f1_score']:.4f}")
    
    api_tool.save(str(output_dir / "api_tool.pkl"))
    results[3] = api_results
    
    if verbose:
        print("\n" + "="*60)
        print("Tool Training Complete")
        print("="*60)
        print(f"Models saved to: {output_dir}")
    
    return results


def load_trained_tools(
    tool_ids: list = None,
    input_dir: str = None,
) -> Dict[int, Any]:
    """
    Load trained tools from disk.
    
    Args:
        tool_ids: Which tools to load (default: all)
        input_dir: Where to load from (default: checkpoints/models)
    
    Returns:
        Dictionary of tool_id -> tool instance
    
    Example:
        >>> tools = load_trained_tools([0, 1, 2])
        >>> prediction = tools[0].predict(X)
    """
    if tool_ids is None:
        tool_ids = [0, 1, 2, 3]
    
    if input_dir is None:
        input_dir = config.models_dir
    
    input_dir = Path(input_dir)
    tools = {}
    
    tool_names = {
        0: ("stats_tool.pkl", StatsAnalyzerTool),
        1: ("anomaly_tool.pkl", AnomalyDetectorTool),
        2: ("classifier_tool.pkl", ClassifierTool),
        3: ("api_tool.pkl", APITool),
    }
    
    for tool_id in tool_ids:
        if tool_id not in tool_names:
            continue
        
        filename, tool_class = tool_names[tool_id]
        tool_path = input_dir / filename
        
        if not tool_path.exists():
            print(f"Warning: Tool {tool_id} not found at {tool_path}")
            continue
        
        # Create and load
        tool = tool_class(tool_id=tool_id)
        tool.load(str(tool_path))
        tools[tool_id] = tool
    
    return tools
