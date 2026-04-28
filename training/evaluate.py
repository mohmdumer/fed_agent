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
import torch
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
    client_splits: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate all agents using their full decision pipeline.

    Each agent is evaluated on its **own local test split** when available,
    falling back to the global test set otherwise.  A representative subset
    of samples is run through the full ``process()`` pipeline so that
    Memory, Planner, Executor, and Communicator are all exercised and their
    statistics (tool_success_rates, confidence averages, observations, etc.)
    are populated with real data — including ground-truth correctness.

    Args:
        agents: List of agents.
        X_test: Global test features (fallback).
        y_test: Global test labels  (fallback).
        client_splits: Optional per-agent data dict with 'X_test'/'y_test'.
        verbose: Whether to print progress.

    Returns:
        Aggregated evaluation results.
    """
    if verbose:
        print("\n" + "="*60)
        print("EVALUATION")
        print("="*60)

    results = {}
    accuracies = []
    f1_scores = []

    for agent in agents:
        # ----- select per-agent test data if available -----
        if (
            client_splits is not None
            and agent.agent_id in client_splits
            and 'X_test' in client_splits[agent.agent_id]
        ):
            X_eval = client_splits[agent.agent_id]['X_test']
            y_eval = client_splits[agent.agent_id]['y_test']
        else:
            X_eval = X_test
            y_eval = y_test

        y_eval_tools = generate_tool_labels_for_data(y_eval, verbose=False)

        # ----- reset memory for fresh evaluation stats -----
        agent.memory.clear()

        # ----- fast batch prediction for final accuracy/F1 -----
        predictions, probabilities = agent.trainer.predict(X_eval)
        predictions = np.array(predictions)

        # ----- Fix E: Warm-start memory so planner doesn't get cold-start defaults -----
        # Seed confidence and anomaly buffers with batch prediction stats.
        # This prevents the planner from seeing recent_confidence=0.5
        # (which always triggers escalation/API gates).
        warmup_size = min(50, len(X_eval))
        for i in range(warmup_size):
            conf = float(np.max(probabilities[i]))
            agent.memory.recent_confidence_values.append(conf)
            # Anomaly score: prediction > 0 means anomaly/attack
            agent.memory.recent_anomaly_scores.append(1.0 if predictions[i] > 0 else 0.0)

        # ----- run full agentic pipeline on a subset -----
        # This populates memory (tool usage, success rates, confidence,
        # anomaly scores, decision history) with real observations.
        process_limit = min(200, len(X_eval))
        indices = np.random.choice(len(X_eval), size=process_limit, replace=False)

        for idx in indices:
            sample = X_eval[idx]
            true_tool = int(y_eval_tools[idx])

            # Full perceive → decide → plan → act → fuse cycle
            outcome = agent.process(sample)

            # Record observation **with ground truth** so memory.store()
            # updates tool_success_counts / confidence_avg / total_observations.
            final = outcome.get('final_decision', {})
            pred_tool = int(agent._to_scalar(final.get('prediction', 0), default=0))
            confidence = float(agent._to_scalar(final.get('confidence', 0.5), default=0.5))
            source_tool = final.get('source_tool')
            used_tool = source_tool if source_tool is not None else (
                outcome['execution_order'][-1] if outcome.get('execution_order') else 0
            )

            agent.memory.store(
                tool_id=int(used_tool),
                input_features=sample,
                output=pred_tool,
                confidence=confidence,
                is_correct=(pred_tool == true_tool),
            )

        # ----- per-tool accuracy on full eval set -----
        per_tool_metrics = {}
        for tool_id in range(4):
            tool_mask = y_eval_tools == tool_id
            if np.sum(tool_mask) == 0:
                continue
            per_tool_metrics[tool_id] = {
                'samples': int(np.sum(tool_mask)),
                'accuracy': float(accuracy_score(
                    y_eval_tools[tool_mask], predictions[tool_mask]
                )),
            }

        # ----- overall metrics -----
        accuracy = accuracy_score(y_eval_tools, predictions)
        f1 = f1_score(y_eval_tools, predictions, average='weighted', zero_division=0)
        cm = confusion_matrix(y_eval_tools, predictions)

        agent_results = {
            'accuracy': float(accuracy),
            'f1_score': float(f1),
            'per_tool_metrics': per_tool_metrics,
            'confusion_matrix': cm.tolist(),
            'memory_stats': {
                'total_observations': agent.memory.total_observations,
                'tool_success_rates': agent.memory.get_tool_success_rates(),
                'anomaly_rate': agent.memory.get_anomaly_rate(),
                'mean_confidence': agent.memory.get_mean_confidence(),
            },
        }

        results[agent.agent_id] = agent_results
        accuracies.append(accuracy)
        f1_scores.append(f1)

        if verbose:
            sr = agent.memory.get_tool_success_rates()
            print(
                f"  Agent {agent.agent_id}: "
                f"Accuracy={accuracy:.4f}, F1={f1:.4f}, "
                f"ToolReliability=[{sr[0]:.2f},{sr[1]:.2f},{sr[2]:.2f},{sr[3]:.2f}]"
            )

    # ----- aggregate -----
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
