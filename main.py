"""
Main Orchestrator for Federated Multi-Agent Tool-Using IoT System

Purpose:
--------
Complete end-to-end workflow orchestration for the system.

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

Usage:
------
python main.py
"""

import numpy as np
import torch
from pathlib import Path
import sys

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
    
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  FEDERATED MULTI-AGENT TOOL-USING IoT SYSTEM".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    
    # Set random seeds
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    
    print_config_summary()
    
    # ========================================================================
    # PHASE 1: DATA PREPROCESSING
    # ========================================================================
    print_phase(1, "DATA PREPROCESSING")
    
    print("Loading N-BaIoT dataset...")
    features, labels, device_ids = load_nbaiot_dataset()
    print(f"  Loaded {len(features)} samples with {features.shape[1]} features")
    
    print("\nPreprocessing data...")
    split_data = preprocess_nbaiot_data((features, labels, device_ids))
    X_train = split_data['X_train']
    X_test = split_data['X_test']
    y_train = split_data['y_train']
    y_test = split_data['y_test']
    print(f"  Train set: {len(X_train)} samples")
    print(f"  Test set: {len(X_test)} samples")
    
    print("\nGenerating tool labels...")
    y_train_tools = generate_tool_labels_for_data(y_train, verbose=True)
    
    # ========================================================================
    # PHASE 2: TOOL TRAINING
    # ========================================================================
    print_phase(2, "TOOL TRAINING")
    
    print("Training individual tools offline...")
    tool_results = train_and_save_tools(
        X_train, y_train,
        X_test, y_test,
        verbose=True,
    )
    
    print("\nTool Training Summary:")
    for tool_id, results in tool_results.items():
        tool_names = ["Stats", "Anomaly", "Classifier", "API"]
        status = results.get('status', 'unknown')
        print(f"  Tool {tool_id} ({tool_names[tool_id]}): {status}")
    
    # ========================================================================
    # PHASE 3: AGENT CREATION
    # ========================================================================
    print_phase(3, "AGENT CREATION")
    
    print(f"Creating {config.num_clients} IoT agents...")
    agents = create_agents(num_agents=config.num_clients)
    
    print("Registering trained tools with agents...")
    for agent in agents:
        tools_dict = load_trained_tools()
        for tool_id, tool in tools_dict.items():
            agent.executor.register_tool(tool_id, tool)
    
    print(f"  Created {len(agents)} agents")
    for agent in agents:
        agent.executor.print_status()
    
    # ========================================================================
    # PHASE 4: CLIENT DATA DISTRIBUTION
    # ========================================================================
    print_phase(4, "CLIENT DATA DISTRIBUTION")
    
    print(f"Distributing data across {config.num_clients} clients...")
    client_splits = create_client_splits(
        X_train, y_train,
        device_ids=split_data.get('device_train'),
        distribution="non_iid",
        num_clients=config.num_clients,
        alpha=0.1,
    )
    
    print(f"  Data distributed to {len(client_splits)} clients")
    
    # ========================================================================
    # PHASE 5: LOCAL TRAINING (PRE-FL)
    # ========================================================================
    print_phase(5, "LOCAL TRAINING (PRE-FL BASELINE)")
    
    print("Training agents locally on their data...")
    local_results = train_all_agents_local(
        agents, client_splits, None,
        X_test=X_test, y_test=y_test,
        verbose=True,
    )
    
    # ========================================================================
    # PHASE 6: PRE-FL EVALUATION
    # ========================================================================
    print_phase(6, "PRE-FL EVALUATION")
    
    print("Evaluating agents before federated learning...")
    pre_fl_results = evaluate_all_agents(agents, X_test, y_test, verbose=True)
    
    pre_fl_accuracy = pre_fl_results['mean_accuracy']
    pre_fl_f1 = pre_fl_results['mean_f1_score']
    
    # ========================================================================
    # PHASE 7: FEDERATED LEARNING SIMULATION
    # ========================================================================
    print_phase(7, f"FEDERATED LEARNING SIMULATION ({config.num_rounds} rounds)")
    
    print("Simulating federated learning (local training + weight aggregation)...\n")
    
    fl_history = {
        'round_accuracies': [],
        'aggregated_models': [],
    }
    
    for fl_round in range(config.num_rounds):
        print(f"FL Round {fl_round + 1}/{config.num_rounds}")
        
        # Phase 7a: Local training
        round_accuracies = []
        for agent in agents:
            client_id = agent.agent_id
            if client_id not in client_splits:
                continue
            
            data = client_splits[client_id]
            X_client = data['X']
            y_client = data['y']
            
            # Train locally
            train_results = agent.local_train(
                X_client, y_client,
                epochs=config.local_epochs,
                batch_size=config.batch_size,
                verbose=False,
            )
            
            accuracy = train_results.get('final_train_accuracy', 0)
            round_accuracies.append(accuracy)
        
        mean_round_acc = np.mean(round_accuracies) if round_accuracies else 0
        
        # Phase 7b: Weight aggregation (FedAvg)
        print(f"  Local training complete. Mean accuracy: {mean_round_acc:.4f}")
        
        # Collect weights from all agents
        all_weights = [agent.get_model_weights() for agent in agents]
        sample_counts = [len(client_splits[agent.agent_id]['X']) for agent in agents]
        total_samples = sum(sample_counts)
        
        # Aggregate weights (simple average)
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
        
        print(f"  Weight aggregation complete (FedAvg)")
        
        fl_history['round_accuracies'].append(mean_round_acc)
    
    print("\nFederated Learning Complete")
    
    # ========================================================================
    # PHASE 8: POST-FL EVALUATION
    # ========================================================================
    print_phase(8, "POST-FL EVALUATION")
    
    print("Evaluating agents after federated learning...")
    post_fl_results = evaluate_all_agents(agents, X_test, y_test, verbose=True)
    
    post_fl_accuracy = post_fl_results['mean_accuracy']
    post_fl_f1 = post_fl_results['mean_f1_score']
    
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
    print(f"  Number of Agents:             {config.num_clients}")
    print(f"  Total Training Samples:       {len(X_train)}")
    print(f"  Total Test Samples:           {len(X_test)}")
    print("="*70)
    
    print(f"\nFL Convergence (Round Accuracies):")
    for round_idx, acc in enumerate(fl_history['round_accuracies']):
        print(f"  Round {round_idx + 1}: {acc:.4f}")
    
    # Print system statistics
    print("\n" + "="*70)
    print("SYSTEM STATISTICS")
    print("="*70)
    
    # Agent statistics
    print("\nAgent Memory & Communication:")
    for agent in agents:
        summary = agent.get_summary()
        print(f"  Agent {agent.agent_id}:")
        print(f"    Memory experiences: {summary['memory_size']}")
        print(f"    Training history: {summary['training_history_len']} epochs")
    
    print("\n" + "="*70)
    print("EXECUTION COMPLETE")
    print("="*70)
    
    return {
        'pre_fl': pre_fl_results,
        'post_fl': post_fl_results,
        'comparison': comparison,
        'fl_rounds': fl_history['round_accuracies'],
        'agents': agents,
        'client_splits': client_splits,
    }


if __name__ == "__main__":
    try:
        results = main()
        print("\n✓ System executed successfully!")
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
