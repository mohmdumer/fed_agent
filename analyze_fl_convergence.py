"""
FL Convergence Analysis and Visualization Script

Analyzes federated learning convergence patterns from results logs.
Generates visualizations for:
- Test accuracy convergence
- Tool entropy evolution
- Escalation frequency trends
- Per-agent heterogeneity
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Dict, List, Optional


def load_fl_convergence(log_dir: Path) -> Dict:
    """Load FL convergence data from results directory."""
    convergence_file = log_dir / "fl_convergence.json"
    
    if not convergence_file.exists():
        print(f"Error: {convergence_file} not found")
        return {}
    
    with open(convergence_file, 'r') as f:
        return json.load(f)


def load_agent_decisions(log_dir: Path) -> List[Dict]:
    """Load agent decision logs."""
    decisions_file = log_dir / "agent_decisions.json"
    
    if not decisions_file.exists():
        print(f"Warning: {decisions_file} not found")
        return []
    
    with open(decisions_file, 'r') as f:
        return json.load(f)


def plot_convergence(convergence_data: Dict, output_file: Optional[Path] = None):
    """Plot FL convergence curves."""
    if not convergence_data:
        print("No convergence data to plot")
        return
    
    rounds = [r['round'] for r in convergence_data]
    train_accs = [r['accuracy'] for r in convergence_data]
    test_accs = [r.get('test_accuracy', r['accuracy']) for r in convergence_data]
    f1_scores = [r.get('f1_score', 0) for r in convergence_data]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Test Accuracy Convergence
    ax = axes[0, 0]
    ax.plot(rounds, test_accs, 'b-o', label='Test Accuracy', linewidth=2, markersize=4)
    ax.set_xlabel('FL Round')
    ax.set_ylabel('Accuracy')
    ax.set_title('Test Accuracy Convergence')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 2: Train vs Test Accuracy
    ax = axes[0, 1]
    ax.plot(rounds, train_accs, 'g-o', label='Training Accuracy', linewidth=2, markersize=4)
    ax.plot(rounds, test_accs, 'b-s', label='Test Accuracy', linewidth=2, markersize=4)
    ax.set_xlabel('FL Round')
    ax.set_ylabel('Accuracy')
    ax.set_title('Training vs Test Accuracy')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 3: F1 Score Evolution
    ax = axes[1, 0]
    if any(f > 0 for f in f1_scores):
        ax.plot(rounds, f1_scores, 'r-^', label='F1 Score', linewidth=2, markersize=4)
        ax.set_xlabel('FL Round')
        ax.set_ylabel('F1 Score')
        ax.set_title('F1 Score Evolution')
        ax.grid(True, alpha=0.3)
        ax.legend()
    else:
        ax.text(0.5, 0.5, 'No F1 Score data', ha='center', va='center', transform=ax.transAxes)
    
    # Plot 4: Per-Agent Accuracy Std Dev
    ax = axes[1, 1]
    agent_std_devs = []
    for round_data in convergence_data:
        per_agent_accs = round_data.get('per_agent_accuracies', {})
        if per_agent_accs:
            agent_std = np.std(list(per_agent_accs.values()))
            agent_std_devs.append(agent_std)
        else:
            agent_std_devs.append(0)
    
    if any(s > 0 for s in agent_std_devs):
        ax.plot(rounds, agent_std_devs, 'purple', marker='d', linewidth=2, markersize=4,
                label='Agent Accuracy Std Dev')
        ax.set_xlabel('FL Round')
        ax.set_ylabel('Standard Deviation')
        ax.set_title('Per-Agent Heterogeneity (Std Dev of Accuracies)')
        ax.grid(True, alpha=0.3)
        ax.legend()
    else:
        ax.text(0.5, 0.5, 'No per-agent data', ha='center', va='center', transform=ax.transAxes)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"[OK] Convergence plot saved to: {output_file}")
    else:
        plt.show()


def print_convergence_analysis(convergence_data: Dict, agent_decisions: List[Dict]):
    """Print detailed convergence analysis."""
    if not convergence_data:
        return
    
    print("\n" + "="*80)
    print("FL CONVERGENCE ANALYSIS")
    print("="*80)
    
    # Initial state
    first_round = convergence_data[0]
    print(f"\nRound 1 Metrics:")
    print(f"  Training Accuracy:      {first_round['accuracy']:.4f}")
    print(f"  F1 Score:               {first_round.get('f1_score', 0):.4f}")
    
    # Final state
    last_round = convergence_data[-1]
    print(f"\nRound {last_round['round']} Metrics (Final):")
    print(f"  Training Accuracy:      {last_round['accuracy']:.4f}")
    print(f"  F1 Score:               {last_round.get('f1_score', 0):.4f}")
    
    # Improvement
    train_improvement = last_round['accuracy'] - first_round['accuracy']
    print(f"\nTraining Improvement:")
    print(f"  Accuracy Delta:         {train_improvement:+.4f}")
    
    # Convergence behavior
    accs = [r['accuracy'] for r in convergence_data]
    convergence_rounds = 0
    for i in range(1, len(accs)):
        if abs(accs[i] - accs[i-1]) < 0.001:  # Less than 0.1% change
            convergence_rounds += 1
        else:
            convergence_rounds = 0
    
    print(f"\nConvergence Status:")
    print(f"  Total Rounds:           {len(convergence_data)}")
    print(f"  Consecutive stable rounds: {convergence_rounds}")
    print(f"  Converged:              {'Yes' if convergence_rounds >= 3 else 'No'}")
    
    # Agent heterogeneity
    agent_std_devs = []
    for round_data in convergence_data:
        per_agent_accs = round_data.get('per_agent_accuracies', {})
        if per_agent_accs:
            agent_std = np.std(list(per_agent_accs.values()))
            agent_std_devs.append(agent_std)
    
    if agent_std_devs:
        print(f"\nAgent Heterogeneity (Std Dev of Accuracies):")
        print(f"  Round 1:                {agent_std_devs[0]:.4f}")
        print(f"  Round {len(convergence_data)}:  {agent_std_devs[-1]:.4f}")
        print(f"  Trend:                  {'Decreasing' if agent_std_devs[-1] < agent_std_devs[0] else 'Increasing'}")
    
    # Tool entropy trend
    tool_entropies = [r.get('tool_entropy', 0) for r in convergence_data]
    if any(e > 0 for e in tool_entropies):
        print(f"\nTool Selection Diversity:")
        print(f"  Round 1 Entropy:        {tool_entropies[0]:.3f}")
        print(f"  Round {len(convergence_data)} Entropy: {tool_entropies[-1]:.3f}")
    
    # Agent decision insights
    if agent_decisions:
        print(f"\nAgent Decision Insights:")
        total_observations = sum(a.get('total_observations', 0) for a in agent_decisions)
        print(f"  Total Observations:     {total_observations:,}")
        
        total_anomalies = sum(a.get('anomaly_rate', 0) * a.get('total_observations', 1) 
                             for a in agent_decisions)
        anomaly_rate = total_anomalies / max(1, total_observations)
        print(f"  Overall Anomaly Rate:   {anomaly_rate:.2%}")
        
        # Tool usage distribution
        print(f"\n  Tool Usage Distribution:")
        all_tool_counts = {i: 0 for i in range(4)}
        for agent in agent_decisions:
            for tool_id, count in agent.get('tool_usage_counts', {}).items():
                all_tool_counts[int(tool_id)] += count
        
        total_uses = sum(all_tool_counts.values())
        tool_names = ['Stats', 'Anomaly', 'Classifier', 'API']
        for tool_id, count in sorted(all_tool_counts.items()):
            pct = 100 * count / max(1, total_uses)
            print(f"    Tool {tool_id} ({tool_names[tool_id]:10s}): {pct:6.1f}%  ({count:,} uses)")
    
    print("="*80)


def main():
    """Main entry point."""
    from argparse import ArgumentParser
    
    parser = ArgumentParser(description="Analyze FL convergence results")
    parser.add_argument(
        "--log-dir",
        type=str,
        required=True,
        help="Path to results log directory (e.g., logs/run_20260428_023857)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save convergence plot (PNG format)"
    )
    
    args = parser.parse_args()
    
    log_dir = Path(args.log_dir)
    if not log_dir.exists():
        print(f"Error: Log directory not found: {log_dir}")
        return
    
    print(f"Analyzing FL convergence from: {log_dir}")
    
    # Load data
    convergence_data = load_fl_convergence(log_dir)
    agent_decisions = load_agent_decisions(log_dir)
    
    # Print analysis
    print_convergence_analysis(convergence_data, agent_decisions)
    
    # Plot convergence
    output_file = Path(args.output) if args.output else None
    plot_convergence(convergence_data, output_file)


if __name__ == "__main__":
    main()
