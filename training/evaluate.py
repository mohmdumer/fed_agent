"""
Evaluation Module

Purpose:
--------
Comprehensive evaluation of agents and system performance.
Metrics:
- Tool selection accuracy
- Per-tool F1 scores
- Agent performance
- Federated learning convergence
- Communication efficiency

Features:
---------
- Per-agent evaluation
- Aggregated metrics
- Convergence analysis
- Comparison (pre/post FL)
"""

from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from agents import IoTAgent
from preprocessing import generate_tool_labels_for_data


def evaluate_agent_tool_selection(
    agent: IoTAgent,
    X_test: np.ndarray,
    y_test: np.ndarray,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate agent's tool selection accuracy.
    
    Args:
        agent: Agent to evaluate
        X_test: Test features
        y_test: Test labels (raw class labels)
        verbose: Whether to print details
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Generate tool labels
    y_test_tools = generate_tool_labels_for_data(y_test, verbose=False)
    
    # Get tool predictions
    from agents.tool_selector_model import ToolSelectorTrainer
    predictions, probabilities = agent.trainer.predict(X_test)
    
    # Compute metrics
    accuracy = accuracy_score(y_test_tools, predictions)
    f1 = f1_score(y_test_tools, predictions, average='weighted', zero_division=0)
    
    # Per-tool metrics
    per_tool_metrics = {}
    for tool_id in range(4):
        tool_mask = y_test_tools == tool_id
        if np.sum(tool_mask) == 0:
            continue
        
        tool_accuracy = accuracy_score(
            y_test_tools[tool_mask],
            predictions[tool_mask]
        )
        per_tool_metrics[tool_id] = {
            'samples': np.sum(tool_mask),
            'accuracy': float(tool_accuracy),
        }
    
    # Confusion matrix
    cm = confusion_matrix(y_test_tools, predictions)
    
    results = {
        'accuracy': float(accuracy),
        'f1_score': float(f1),
        'per_tool_metrics': per_tool_metrics,
        'confusion_matrix': cm.tolist(),
        'mean_confidence': float(np.mean(np.max(probabilities, axis=1))),
    }
    
    if verbose:
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        print(f"  Mean Confidence: {results['mean_confidence']:.4f}")
    
    return results


def evaluate_all_agents(
    agents: List[IoTAgent],
    X_test: np.ndarray,
    y_test: np.ndarray,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate all agents.
    
    Args:
        agents: List of agents
        X_test: Test features
        y_test: Test labels
        verbose: Whether to print progress
    
    Returns:
        Aggregated evaluation results
    """
    if verbose:
        print("\n" + "="*60)
        print("EVALUATION")
        print("="*60)
    
    results = {}
    accuracies = []
    f1_scores = []
    
    for agent in agents:
        agent_results = evaluate_agent_tool_selection(agent, X_test, y_test, verbose=False)
        results[agent.agent_id] = agent_results
        accuracies.append(agent_results['accuracy'])
        f1_scores.append(agent_results['f1_score'])
        
        if verbose:
            print(f"  Agent {agent.agent_id}: "
                  f"Accuracy={agent_results['accuracy']:.4f}, "
                  f"F1={agent_results['f1_score']:.4f}")
    
    # Aggregate
    return {
        'per_agent': results,
        'mean_accuracy': float(np.mean(accuracies)),
        'std_accuracy': float(np.std(accuracies)),
        'mean_f1_score': float(np.mean(f1_scores)),
        'std_f1_score': float(np.std(f1_scores)),
    }


def evaluate_fl_convergence(
    metrics_history: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    Analyze FL convergence from metrics history.
    
    Args:
        metrics_history: History from FedAvgStrategy
    
    Returns:
        Convergence analysis
    """
    fit_metrics = metrics_history.get('fit_metrics', [])
    eval_metrics = metrics_history.get('evaluate_metrics', [])
    
    if not fit_metrics:
        return {'status': 'no_data'}
    
    # Extract convergence data
    rounds = [m.get('round', i) for i, m in enumerate(fit_metrics)]
    train_accuracies = [m.get('accuracy', 0) for m in fit_metrics]
    
    if eval_metrics:
        val_accuracies = [m.get('val_accuracy', 0) for m in eval_metrics]
        val_losses = [m.get('loss', 0) for m in eval_metrics]
    else:
        val_accuracies = []
        val_losses = []
    
    # Convergence analysis
    if len(train_accuracies) > 1:
        accuracy_improvement = train_accuracies[-1] - train_accuracies[0]
        improvement_per_round = accuracy_improvement / len(train_accuracies)
    else:
        accuracy_improvement = 0
        improvement_per_round = 0
    
    return {
        'num_rounds': len(fit_metrics),
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies if val_accuracies else None,
        'val_losses': val_losses if val_losses else None,
        'initial_accuracy': float(train_accuracies[0]) if train_accuracies else 0,
        'final_accuracy': float(train_accuracies[-1]) if train_accuracies else 0,
        'accuracy_improvement': float(accuracy_improvement),
        'improvement_per_round': float(improvement_per_round),
    }


def compare_pre_post_fl(
    pre_fl_results: Dict[str, Any],
    post_fl_results: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare performance before and after FL.
    
    Args:
        pre_fl_results: Evaluation before FL
        post_fl_results: Evaluation after FL
    
    Returns:
        Comparison and improvement metrics
    """
    pre_acc = pre_fl_results['mean_accuracy']
    post_acc = post_fl_results['mean_accuracy']
    
    pre_f1 = pre_fl_results['mean_f1_score']
    post_f1 = post_fl_results['mean_f1_score']
    
    return {
        'pre_fl_accuracy': pre_acc,
        'post_fl_accuracy': post_acc,
        'accuracy_improvement': post_acc - pre_acc,
        'accuracy_improvement_pct': 100 * (post_acc - pre_acc) / pre_acc if pre_acc > 0 else 0,
        'pre_fl_f1': pre_f1,
        'post_fl_f1': post_f1,
        'f1_improvement': post_f1 - pre_f1,
    }


def print_evaluation_report(
    results: Dict[str, Any],
    title: str = "EVALUATION REPORT",
) -> None:
    """
    Print formatted evaluation report.
    
    Args:
        results: Evaluation results
        title: Report title
    """
    print("\n" + "="*60)
    print(title)
    print("="*60)
    
    if 'per_agent' in results:
        print("\nPer-Agent Performance:")
        for agent_id, metrics in results['per_agent'].items():
            print(f"  Agent {agent_id}: Accuracy={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}")
    
    if 'mean_accuracy' in results:
        print(f"\nAggregate Performance:")
        print(f"  Mean Accuracy: {results['mean_accuracy']:.4f} ± {results['std_accuracy']:.4f}")
        print(f"  Mean F1 Score: {results['mean_f1_score']:.4f} ± {results['std_f1_score']:.4f}")
    
    if 'accuracy_improvement' in results:
        print(f"\nFL Impact:")
        print(f"  Accuracy Improvement: {results['accuracy_improvement']:.4f} "
              f"({results['accuracy_improvement_pct']:.2f}%)")
        print(f"  F1 Score Improvement: {results['f1_improvement']:.4f}")
    
    print("="*60)
