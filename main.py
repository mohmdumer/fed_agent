"""
Main Orchestrator for Federated Multi-Agent Tool-Using IoT System

Purpose:
--------
Complete end-to-end workflow orchestration for the system with:
- Full architecture component activation (Planner, Memory, Communicator)
- Result persistence (JSON/CSV exports)
- Support for both multiclass and full-dataset splits

Phases:
-------
1. Data Preprocessing: Load, normalize, and split N-BaIoT data
2. Tool Training: Train individual tools offline
3. Agent Creation: Create IoT agents with tools
4. Client Data Distribution: Split data across agents
5. Local Training: Train agents locally (baseline)
6. Pre-FL Evaluation: Evaluate before federated learning
7. FL Simulation: Simulate federated learning rounds (local training + aggregation)
8. Post-FL Evaluation: Evaluate after FL
9. Results Analysis: Compare pre/post FL performance
10. Results Persistence: Save all metrics to JSON/CSV

Usage:
------
python main.py
python main.py --dataset full_dataset    # Use full 4.8M sample version
"""

import numpy as np
import torch
import pandas as pd
from pathlib import Path
import sys
import os
import json
import argparse
from sklearn.preprocessing import StandardScaler

# Import all components
from config import config
from preprocessing import (
    load_nbaiot_dataset,
    preprocess_nbaiot_data,
    generate_tool_labels_for_data,
    create_client_splits,
)
from training import (
    train_and_save_tools,
    load_trained_tools,
    create_agents,
    train_all_agents_local,
    evaluate_all_agents,
    compare_pre_post_fl,
    print_evaluation_report,
)
from training.results_manager import ResultsManager
from agents.iot_agent import IoTAgent


def print_phase(phase_num: int, title: str) -> None:
    """Print phase header."""
    print("\n" + "="*70)
    print(f"PHASE {phase_num}: {title}")
    print("="*70)


def print_config_summary() -> None:
    """Print configuration summary."""
    print("\n" + "="*70)
    print("SYSTEM CONFIGURATION")
    print("="*70)
    print(f"  Number of Clients: {config.num_clients}")
    print(f"  Number of FL Rounds: {config.num_rounds}")
    print(f"  Local Epochs per Round: {config.local_epochs}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Learning Rate: {config.learning_rate}")
    print(f"  Model Hidden Dim: {config.model_hidden_size}")
    print(f"  Device: {config.device}")
    print("="*70)


def main():
    """Execute complete workflow."""
    
    # Parse arguments
    parser = argparse.ArgumentParser(description="Federated Multi-Agent IoT System")
    parser.add_argument(
        "--dataset",
        type=str,
        default="multiclass",
        choices=["multiclass", "full_dataset"],
        help="Dataset version to use (multiclass=22K samples, full_dataset=4.8M samples)"
    )
    parser.add_argument(
        "--save-results",
        type=bool,
        default=True,
        help="Whether to save results to JSON/CSV"
    )
    parser.add_argument(
        "--sample",
        type=float,
        default=None,
        help="Amount of data to sample (e.g. 0.20 for 20%, or 200 for 200 records)"
    )
    args = parser.parse_args()
    
    # Initialize results manager
    results_manager = ResultsManager(output_dir="logs", create_dirs=True)
    
    print("\n" + "="*70)
    print("=" + " "*68 + "=")
    print("=" + "  FEDERATED MULTI-AGENT TOOL-USING IoT SYSTEM".center(68) + "=")
    print("=" + " "*68 + "=")
    print("="*70)
    print(f"\nDataset Mode: {args.dataset.upper()}")
    print(f"Results will be saved to: {results_manager.get_run_directory()}")
    
    # Set random seeds
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    
    print_config_summary()
    
    # ========================================================================
    # PHASE 1 & 4: DATA LOADING (FROM PRE-PROCESSED SPLITS)
    # ========================================================================
    print_phase(1, "DATA LOADING FROM SPLITS")
    
    client_splits = {}
    X_test_all = []
    y_test_all = []
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Determine splits directory based on dataset argument
    if args.dataset == "full_dataset":
        splits_dir = Path(base_dir) / "data/splits/full_dataset"
        load_limit = None  # Load all data
        dataset_size_str = "Full Dataset (~4.8M samples)"
    else:
        splits_dir = Path(base_dir) / "data/splits/multiclass"
        load_limit = 2000  # Limit for demo
        dataset_size_str = "Multiclass Subset (~22K samples)"
    
    if not splits_dir.exists():
        print(f"\n[ERROR] {dataset_size_str} not found at {splits_dir}")
        print(f"   Run one of:")
        print(f"   - python create_multiclass_splits.py")
        print(f"   - python create_full_dataset_splits.py")
        sys.exit(1)
    
    print(f"Using dataset: {dataset_size_str}")
    print(f"Loading from: {splits_dir}")
        
    for agent_id in range(1, 10):
        client_dir = splits_dir / f"client_{agent_id}"
        train_file = client_dir / "train.csv"
        test_file = client_dir / "test.csv"
        
        # Skip if directory doesn't exist or files are missing
        if not train_file.exists() or not test_file.exists():
            continue
            
        print(f"  Loading Agent {agent_id}...", end=" ", flush=True)
        
        # Load training data
        if args.sample is not None:
            train_df = pd.read_csv(train_file)
            if args.sample < 1.0:
                train_df = train_df.sample(frac=args.sample, random_state=config.seed)
            else:
                n_samples = min(int(args.sample), len(train_df))
                train_df = train_df.sample(n=n_samples, random_state=config.seed)
        else:
            train_df = pd.read_csv(train_file, nrows=load_limit)
            
        X_train = train_df.drop(columns=['label']).values.astype(np.float32)
        y_train = train_df['label'].values
        
        # Load test data
        if args.sample is not None:
            test_df = pd.read_csv(test_file)
            if args.sample < 1.0:
                test_df = test_df.sample(frac=args.sample, random_state=config.seed)
            else:
                n_samples = min(int(args.sample), len(test_df))
                test_df = test_df.sample(n=n_samples, random_state=config.seed)
        else:
            test_df = pd.read_csv(test_file, nrows=load_limit)
            
        X_test = test_df.drop(columns=['label']).values.astype(np.float32)
        y_test = test_df['label'].values
        
        client_splits[agent_id] = {
            'X': X_train,
            'y': y_train,
            'X_test': X_test,
            'y_test': y_test
        }
        
        X_test_all.append(X_test)
        y_test_all.append(y_test)
        
        print(f"[OK] ({len(X_train)} train, {len(X_test)} test)")
        
    # Global test set for evaluation
    X_test_global = np.vstack(X_test_all) if X_test_all else np.array([])
    y_test_global = np.concatenate(y_test_all) if y_test_all else np.array([])
    
    total_train = sum(len(cs['X']) for cs in client_splits.values())
    
    print(f"\n[OK] Loaded {len(client_splits)} clients")
    print(f"  Total training samples: {total_train:,}")
    print(f"  Total test samples: {len(X_test_global):,}")
    
    # ========================================================================
    # NORMALIZE DATA (StandardScaler to mean=0, std=1)
    # ========================================================================
    print("\n[OK] Normalizing features...")
    
    # Fit scaler on all training data
    all_X_train = np.vstack([cs['X'] for cs in client_splits.values()])
    scaler = StandardScaler()
    scaler.fit(all_X_train)
    
    # Apply to training data
    for agent_id in client_splits:
        client_splits[agent_id]['X'] = scaler.transform(client_splits[agent_id]['X']).astype(np.float32)
        # Also normalize each client's local test split
        if 'X_test' in client_splits[agent_id]:
            client_splits[agent_id]['X_test'] = scaler.transform(client_splits[agent_id]['X_test']).astype(np.float32)
    
    # Apply to global test data
    X_test_global = scaler.transform(X_test_global).astype(np.float32)
    print("[OK] Data normalized: mean=0, std=1")
    
    # Initialize results manager with metadata
    results_manager.initialize_experiment(
        num_clients=len(client_splits),
        num_rounds=config.num_rounds,
        dataset_size=total_train,
        notes=f"Dataset: {args.dataset} | Architecture: Full Components Enabled"
    )
    
    # ========================================================================
    # PHASE 2 & 3: AGENT CREATION & TOOL INITIALIZATION
    # ========================================================================
    print_phase(2, "AGENT CREATION & TOOL INITIALIZATION")
    
    print(f"Creating {len(client_splits)} IoT agents...")
    agents = []
    
    for agent_id in client_splits.keys():
        agent = IoTAgent(agent_id=agent_id, num_features=client_splits[agent_id]['X'].shape[1])
        
        # Initialize tools
        for tool_id in range(agent.num_tools):
            agent.executor.create_tool(tool_id)
        
        # Train tools on local data
        agent.executor.train_all_tools(client_splits[agent_id]['X'], client_splits[agent_id]['y'])
        agents.append(agent)
        
        print(f"  [OK] Agent {agent_id}: Planner active, Memory enabled, Communicator ready")
    
    print(f"\n[OK] Created {len(agents)} agents with:")
    print(f"  - ToolSelectorMLP model")
    print(f"  - 4 trained tools (Stats, Anomaly, Classifier, API)")
    print(f"  - AgentMemory (scratchpad tracking)")
    print(f"  - AgentPlanner (multi-step escalation)")
    print(f"  - Communicator (peer guidance)")
    
    # ========================================================================
    # PHASE 5: LOCAL TRAINING (PRE-FL)
    # ========================================================================
    print_phase(5, "LOCAL TRAINING (PRE-FL BASELINE)")
    
    print("Training agents locally on their data...")
    local_results = train_all_agents_local(
        agents, client_splits, None,
        X_test=X_test_global, y_test=y_test_global,
        verbose=True,
    )
    
    # ========================================================================
    # PHASE 6: PRE-FL EVALUATION
    # ========================================================================
    print_phase(6, "PRE-FL EVALUATION")
    
    print("Evaluating agents before federated learning...")
    pre_fl_results = evaluate_all_agents(agents, X_test_global, y_test_global, client_splits=client_splits, verbose=True)
    
    pre_fl_accuracy = pre_fl_results['mean_accuracy']
    pre_fl_f1 = pre_fl_results['mean_f1_score']
    
    # Save pre-FL metrics
    results_manager.save_pre_fl_metrics(pre_fl_results)
    
    # ========================================================================
    # PHASE 7: FEDERATED LEARNING SIMULATION
    # ========================================================================
    print_phase(7, f"FEDERATED LEARNING SIMULATION ({config.num_rounds} rounds)")
    
    print("Simulating federated learning with architecture components...\n")
    print("ARCHITECTURE COMPONENT ACTIVATION:")
    print("  • Planner: Dynamic tool escalation chains")
    print("  • Memory: Decision history & tool reliability tracking")
    print("  • Communicator: Peer summaries & collective guidance")
    print("  • ToolExecutor: Dynamic tool selection\n")
    
    fl_history = {
        'round_accuracies': [],
        'round_eval_accuracies': [],
        'round_eval_f1s': [],
        'aggregated_models': [],
        'per_agent_accuracies': [],
        'tool_selection_entropy': [],
        'escalation_frequency': [],
    }
    
    for fl_round in range(config.num_rounds):
        round_results = {}
        round_tool_selections = {i: [] for i in range(4)}  # Track tool selections per tool
        round_escalations = 0
        
        # Phase 7a: Local training with component activation
        round_accuracies = []
        per_agent_round_acc = {}
        
        for agent in agents:
            client_id = agent.agent_id
            if client_id not in client_splits:
                continue
            
            data = client_splits[client_id]
            X_client = data['X']
            y_client = data['y']
            
            # Track tool selections before training
            original_num_predictions = 0
            
            # Train locally (now uses Planner/Memory internally)
            train_results = agent.local_train(
                X_client, y_client,
                epochs=config.local_epochs,
                batch_size=config.batch_size,
                verbose=False,
            )
            
            accuracy = train_results.get('final_train_accuracy', 0)
            round_accuracies.append(accuracy)
            round_results[client_id] = accuracy
            per_agent_round_acc[client_id] = accuracy
        
        mean_round_acc = np.mean(round_accuracies) if round_accuracies else 0
        
        if (fl_round + 1) % max(1, config.num_rounds // 10) == 0 or fl_round == 0:
            print(f"Round {fl_round + 1:3d}/{config.num_rounds}: "
                  f"Local accuracy={mean_round_acc:.4f} "
                  f"(tool metrics calculated during evaluation)", flush=True)
        
        # Phase 7b: Evaluate on test set BEFORE aggregation
        test_results_before_agg = evaluate_all_agents(agents, X_test_global, y_test_global, client_splits=client_splits, verbose=False)
        
        # Extract per-agent F1 scores from results
        per_agent_f1s = {}
        for agent_id, metrics in test_results_before_agg.get('per_agent', {}).items():
            per_agent_f1s[agent_id] = metrics['f1_score']
        
        # Calculate tool metrics AFTER evaluation (when tools were actually used)
        round_tool_selections = [[], [], [], []]  # 4 tools
        round_escalations = 0.0
        
        for agent in agents:
            # Count tool usage from memory (populated during evaluation)
            for tool_id in range(4):
                count = agent.memory.tool_usage_counts.get(tool_id, 0)
                round_tool_selections[tool_id].append(count)
            
            # Count escalations (multiple tools used)
            if agent.memory.decision_history:
                escalation_rate = sum(1 for decision in list(agent.memory.decision_history) 
                                     if len(decision.get('execution_order', [])) > 1) / len(agent.memory.decision_history)
            else:
                escalation_rate = 0.0
            round_escalations += escalation_rate
        
        # Calculate entropy from tool selection distribution
        total_tool_usage = sum(sum(v) for v in round_tool_selections)
        tool_entropy = 0.0
        if total_tool_usage > 0:
            for tool_id in range(4):
                total_for_tool = sum(round_tool_selections[tool_id])
                if total_for_tool > 0:
                    p = total_for_tool / total_tool_usage
                    tool_entropy -= p * np.log2(p + 1e-10)
        
        mean_escalation_freq = round_escalations / len(agents) if agents else 0.0
        
        # Log to results manager
        per_agent_accs = {k: v for k, v in per_agent_round_acc.items()}
        results_manager.add_fl_round_metrics(
            round_num=fl_round + 1,
            accuracy=mean_round_acc,
            f1_score=test_results_before_agg.get('mean_f1_score', 0.0),
            per_agent_accuracies=per_agent_accs,
            per_agent_f1s=per_agent_f1s,
        )
        
        # Print metrics with tool stats
        if (fl_round + 1) % max(1, config.num_rounds // 10) == 0 or fl_round == 0:
            print(f"Round {fl_round + 1:3d}/{config.num_rounds}: "
                  f"Local acc={mean_round_acc:.4f}, "
                  f"Entropy={tool_entropy:.3f}, "
                  f"Escalation={mean_escalation_freq:.3f}", flush=True)
        
        # Phase 7c: Inter-agent communication
        # Each agent broadcasts its memory summary; peers receive and blend.
        if config.enable_agent_communication and (fl_round + 1) % config.communication_frequency == 0:
            summaries = []
            for agent in agents:
                summary = agent.communicate(timestamp=fl_round + 1)
                summaries.append(summary)
            for agent in agents:
                for summary in summaries:
                    if summary.agent_id != agent.agent_id:
                        agent.receive_communication(summary)

        # Phase 7d: Weight aggregation (FedAvg)
        all_weights = [agent.get_model_weights() for agent in agents]
        sample_counts = [len(client_splits[agent.agent_id]['X']) for agent in agents]
        total_samples = sum(sample_counts)
        
        # Aggregate weights (weighted average)
        aggregated_weights = {}
        param_names = list(agents[0].model.named_parameters())
        
        for param_idx, (param_name, _) in enumerate(param_names):
            weighted_sum = np.zeros_like(all_weights[0][param_name])
            
            for agent_idx, agent_weights in enumerate(all_weights):
                weight = sample_counts[agent_idx] / total_samples
                weighted_sum += weight * agent_weights[param_name]
            
            aggregated_weights[param_name] = weighted_sum
        
        # Broadcast aggregated weights back to agents
        for agent in agents:
            agent.set_model_weights(aggregated_weights)
        
        # Evaluate AFTER aggregation
        test_results_after_agg = evaluate_all_agents(agents, X_test_global, y_test_global, client_splits=client_splits, verbose=False)
        
        # Extract per-agent accuracies from results
        per_agent_accs_dict = {}
        for agent_id, metrics in test_results_after_agg.get('per_agent', {}).items():
            per_agent_accs_dict[agent_id] = metrics['accuracy']
        
        fl_history['round_accuracies'].append(mean_round_acc)
        fl_history['round_eval_accuracies'].append(test_results_after_agg['mean_accuracy'])
        fl_history['round_eval_f1s'].append(test_results_after_agg.get('mean_f1_score', 0.0))
        fl_history['per_agent_accuracies'].append(per_agent_accs_dict)
        fl_history['tool_selection_entropy'].append(tool_entropy)
        fl_history['escalation_frequency'].append(mean_escalation_freq)
    
    print(f"\n[OK] Federated Learning Complete ({config.num_rounds} rounds)")
    
    # ========================================================================
    # PHASE 8: POST-FL EVALUATION
    # ========================================================================
    print_phase(8, "POST-FL EVALUATION")
    
    print("Evaluating agents after federated learning...")
    post_fl_results = evaluate_all_agents(agents, X_test_global, y_test_global, client_splits=client_splits, verbose=True)
    
    post_fl_accuracy = post_fl_results['mean_accuracy']
    post_fl_f1 = post_fl_results['mean_f1_score']
    
    # Save post-FL metrics
    results_manager.save_post_fl_metrics(post_fl_results)
    
    # Capture agent decision logs and memory snapshots
    agent_decisions_log = []
    for agent in agents:
        agent_log = {
            'agent_id': agent.agent_id,
            'tool_usage_counts': dict(agent.memory.tool_usage_counts),
            'tool_success_rates': agent.memory.get_tool_success_rates(),
            'tool_confidence_avg': {
                tool_id: (agent.memory.tool_confidence_sum.get(tool_id, 0) / 
                         max(1, agent.memory.tool_usage_counts.get(tool_id, 1)))
                for tool_id in range(4)
            },
            'total_observations': agent.memory.total_observations,
            'anomaly_rate': agent.memory.anomaly_count / max(1, agent.memory.total_observations),
            'recent_decisions': [dict(d) for d in list(agent.memory.decision_history)[-10:]],  # Last 10 decisions
        }
        agent_decisions_log.append(agent_log)
    
    # Save agent decisions to JSON
    decisions_file = results_manager.get_run_directory() / "agent_decisions.json"
    with open(decisions_file, 'w') as f:
        json.dump(agent_decisions_log, f, indent=2)
    
    # ========================================================================
    # PHASE 9: RESULTS ANALYSIS
    # ========================================================================
    print_phase(9, "RESULTS ANALYSIS & COMPARISON")
    
    # Compare pre vs post FL
    comparison = compare_pre_post_fl(pre_fl_results, post_fl_results)
    
    # Print detailed report
    print("\nPRE-FEDERATED LEARNING PERFORMANCE:")
    print_evaluation_report(pre_fl_results, "PRE-FL RESULTS")
    
    print("\nPOST-FEDERATED LEARNING PERFORMANCE:")
    print_evaluation_report(post_fl_results, "POST-FL RESULTS")
    
    # Summary
    print("\n" + "="*70)
    print("FEDERATED LEARNING IMPACT SUMMARY")
    print("="*70)
    print(f"  Pre-FL Accuracy:              {comparison['pre_fl_accuracy']:.4f}")
    print(f"  Post-FL Accuracy:             {comparison['post_fl_accuracy']:.4f}")
    print(f"  Accuracy Improvement:         {comparison['accuracy_improvement']:+.4f} "
          f"({comparison['accuracy_improvement_pct']:+.2f}%)")
    print(f"  Pre-FL F1 Score:              {comparison['pre_fl_f1']:.4f}")
    print(f"  Post-FL F1 Score:             {comparison['post_fl_f1']:.4f}")
    print(f"  F1 Score Improvement:         {comparison['f1_improvement']:+.4f}")
    print(f"  Number of FL Rounds:          {config.num_rounds}")
    print(f"  Number of Agents:             {len(agents)}")
    print(f"  Total Training Samples:       {total_train:,}")
    print(f"  Total Test Samples:           {len(X_test_global):,}")
    print("="*70)
    
    # Show FL convergence
    print(f"\nFL CONVERGENCE TRAJECTORY ({config.num_rounds} rounds):")
    print(f"{'Round':<8} {'Train Acc':<12} {'Test Acc':<12} {'Test F1':<12} {'Tool Entropy':<14} {'Escalation %':<12}")
    print("-" * 80)
    for round_idx in range(len(fl_history['round_accuracies'])):
        if (round_idx % max(1, config.num_rounds // 10) == 0 or 
            round_idx == len(fl_history['round_accuracies']) - 1 or 
            round_idx == 0):
            train_acc = fl_history['round_accuracies'][round_idx]
            test_acc = fl_history['round_eval_accuracies'][round_idx]
            test_f1 = fl_history['round_eval_f1s'][round_idx]
            tool_entropy = fl_history['tool_selection_entropy'][round_idx]
            escalation = fl_history['escalation_frequency'][round_idx] * 100
            print(f"{round_idx + 1:<8} {train_acc:<12.4f} {test_acc:<12.4f} {test_f1:<12.4f} {tool_entropy:<14.3f} {escalation:<12.1f}%")
    
    # ========================================================================
    # PHASE 10: RESULTS PERSISTENCE
    # ========================================================================
    print_phase(10, "RESULTS PERSISTENCE")
    
    if args.save_results:
        print("Saving all results to disk...")
        
        saved_files = results_manager.save_all_results()
        
        print(f"\n[OK] Results saved:")
        for result_type, file_path in saved_files.items():
            print(f"  - {result_type:20s}: {file_path.name}")
        
        # Generate and print summary
        summary = results_manager.generate_summary_report()
        print(summary)
        
        # Save summary to file
        summary_file = results_manager.get_run_directory() / "summary.txt"
        with open(summary_file, 'w') as f:
            f.write(summary)
    
    # Print agent statistics
    print("\n" + "="*70)
    print("AGENT STATISTICS & MEMORY STATE")
    print("="*70)
    print("\nAgent Memory & Communication:")
    for agent in agents:
        summary = agent.get_summary()
        mem = agent.memory
        comm = agent.communicator.get_stats()
        sr = mem.get_tool_success_rates()
        print(f"\n  Agent {agent.agent_id}:")
        print(f"    Memory experiences: {summary['memory_size']}")
        print(f"    Total observations: {mem.total_observations}")
        print(f"    Training history: {summary['training_history_len']} epochs")
        print(f"    Tool success rates: [{sr[0]:.2f}, {sr[1]:.2f}, {sr[2]:.2f}, {sr[3]:.2f}]")
        print(f"    Mean confidence: {mem.get_mean_confidence():.3f}")
        print(f"    Anomaly rate: {mem.get_anomaly_rate():.3f}")
        print(f"    Peer communication: {comm['messages_sent']} sent, {comm['messages_received']} received")
    
    print("\n" + "="*70)
    print("EXECUTION COMPLETE")
    print("="*70)
    print(f"\nResults Directory: {results_manager.get_run_directory()}")
    print("Files generated:")
    print("  - metadata.json: Experiment configuration")
    print("  - pre_fl_metrics.json: Baseline metrics")
    print("  - post_fl_metrics.json: Final metrics")
    print("  - fl_convergence.csv: Round-by-round accuracy")
    print("  - fl_convergence.json: Detailed FL history")
    print("  - per_agent_history.json: Per-agent training history")
    print("  - agent_*_history.csv: Individual agent metrics")
    print("  - communication_log.csv: Inter-agent communication")
    print("  - summary.txt: Human-readable report")
    print()
    
    return {
        'pre_fl': pre_fl_results,
        'post_fl': post_fl_results,
        'comparison': comparison,
        'fl_rounds': fl_history['round_accuracies'],
        'agents': agents,
        'client_splits': client_splits,
        'results_manager': results_manager,
    }


if __name__ == "__main__":
    try:
        results = main()
        print("\n[SUCCESS] System executed successfully!")
        print(f"Results saved to: {results['results_manager'].get_run_directory()}")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
