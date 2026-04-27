"""
Results Management & Persistence Module

Purpose:
--------
Save experimental results to JSON and CSV files for analysis and reproducibility.

Features:
- Saves accuracy, F1, precision, recall metrics
- Tracks FL convergence per round
- Captures per-agent and aggregated metrics
- Exports tool selection statistics
- Generates timestamp-based result files
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import numpy as np
import pandas as pd
from dataclasses import asdict, dataclass


@dataclass
class ExperimentMetadata:
    """Metadata about the experiment run."""
    timestamp: str
    num_clients: int
    num_rounds: int
    dataset_size: int
    notes: str = ""


class ResultsManager:
    """Manages saving and organizing experimental results."""
    
    def __init__(self, output_dir: str = "logs", create_dirs: bool = True):
        """
        Initialize results manager.
        
        Args:
            output_dir: Base directory for results
            create_dirs: Whether to create directories if missing
        """
        self.output_dir = Path(output_dir)
        if create_dirs:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create timestamp for this run
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Run-specific directory
        self.run_dir = self.output_dir / f"run_{self.timestamp}"
        if create_dirs:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Storage for current experiment
        self.metadata: Optional[ExperimentMetadata] = None
        self.pre_fl_metrics: Optional[Dict] = None
        self.post_fl_metrics: Optional[Dict] = None
        self.fl_history: List[Dict[str, Any]] = []
        self.per_agent_history: Dict[int, List[Dict]] = {}
        self.communication_log: List[Dict] = []
        
    def initialize_experiment(
        self,
        num_clients: int,
        num_rounds: int,
        dataset_size: int,
        notes: str = ""
    ) -> None:
        """
        Initialize experiment metadata.
        
        Args:
            num_clients: Number of federated clients/agents
            num_rounds: Number of FL rounds
            dataset_size: Total training data size
            notes: Optional experiment notes
        """
        self.metadata = ExperimentMetadata(
            timestamp=self.timestamp,
            num_clients=num_clients,
            num_rounds=num_rounds,
            dataset_size=dataset_size,
            notes=notes,
        )
    
    def save_pre_fl_metrics(self, metrics: Dict[str, Any]) -> None:
        """Save pre-FL evaluation results."""
        self.pre_fl_metrics = metrics
    
    def save_post_fl_metrics(self, metrics: Dict[str, Any]) -> None:
        """Save post-FL evaluation results."""
        self.post_fl_metrics = metrics
    
    def add_fl_round_metrics(
        self,
        round_num: int,
        accuracy: float,
        f1_score: float,
        per_agent_accuracies: Dict[int, float],
        per_agent_f1s: Dict[int, float],
        model_weights_stats: Optional[Dict] = None,
    ) -> None:
        """
        Log metrics for a single FL round.
        
        Args:
            round_num: FL round number (1-indexed)
            accuracy: Global test accuracy
            f1_score: Global test F1 score
            per_agent_accuracies: Per-agent accuracies
            per_agent_f1s: Per-agent F1 scores
            model_weights_stats: Optional stats about model weights
        """
        entry = {
            'round': round_num,
            'accuracy': float(accuracy),
            'f1_score': float(f1_score),
            'per_agent_accuracies': {
                int(k): float(v) for k, v in per_agent_accuracies.items()
            },
            'per_agent_f1s': {
                int(k): float(v) for k, v in per_agent_f1s.items()
            },
        }
        if model_weights_stats:
            entry['weights_stats'] = model_weights_stats
        
        self.fl_history.append(entry)
    
    def add_agent_round_metrics(
        self,
        agent_id: int,
        round_num: int,
        local_accuracy: float,
        tool_distribution: Dict[int, float],
        memory_insights: Optional[Dict] = None,
    ) -> None:
        """
        Log per-agent metrics during training.
        
        Args:
            agent_id: Agent ID
            round_num: Round number
            local_accuracy: Local training accuracy
            tool_distribution: Distribution of tool selections
            memory_insights: Optional memory state snapshots
        """
        if agent_id not in self.per_agent_history:
            self.per_agent_history[agent_id] = []
        
        entry = {
            'round': round_num,
            'local_accuracy': float(local_accuracy),
            'tool_distribution': {int(k): float(v) for k, v in tool_distribution.items()},
        }
        if memory_insights:
            entry['memory'] = memory_insights
        
        self.per_agent_history[agent_id].append(entry)
    
    def add_communication_event(
        self,
        from_agent: int,
        to_agent: Optional[int],
        event_type: str,
        payload_bytes: int,
        round_num: int,
    ) -> None:
        """
        Log inter-agent communication events.
        
        Args:
            from_agent: Sending agent ID
            to_agent: Receiving agent ID (None for broadcast)
            event_type: Type of communication (summary, guidance, etc.)
            payload_bytes: Size of transmitted data
            round_num: Round during which communication occurred
        """
        self.communication_log.append({
            'from_agent': from_agent,
            'to_agent': to_agent,
            'event_type': event_type,
            'payload_bytes': payload_bytes,
            'round': round_num,
        })
    
    def save_all_results(self) -> Dict[str, Path]:
        """
        Save all collected results to disk.
        
        Returns:
            Dictionary mapping result type to file path
        """
        saved_files = {}
        
        # 1. Save experiment metadata
        if self.metadata:
            metadata_file = self.run_dir / "metadata.json"
            with open(metadata_file, 'w') as f:
                json.dump(asdict(self.metadata), f, indent=2)
            saved_files['metadata'] = metadata_file
        
        # 2. Save pre-FL metrics
        if self.pre_fl_metrics:
            pre_fl_file = self.run_dir / "pre_fl_metrics.json"
            with open(pre_fl_file, 'w') as f:
                json.dump(self._serialize_metrics(self.pre_fl_metrics), f, indent=2)
            saved_files['pre_fl'] = pre_fl_file
        
        # 3. Save post-FL metrics
        if self.post_fl_metrics:
            post_fl_file = self.run_dir / "post_fl_metrics.json"
            with open(post_fl_file, 'w') as f:
                json.dump(self._serialize_metrics(self.post_fl_metrics), f, indent=2)
            saved_files['post_fl'] = post_fl_file
        
        # 4. Save FL convergence history as CSV
        if self.fl_history:
            convergence_file = self.run_dir / "fl_convergence.csv"
            df = pd.DataFrame(self.fl_history)
            df.to_csv(convergence_file, index=False)
            saved_files['convergence'] = convergence_file
            
            # Also save as JSON for richer structure
            convergence_json = self.run_dir / "fl_convergence.json"
            with open(convergence_json, 'w') as f:
                json.dump(self.fl_history, f, indent=2)
            saved_files['convergence_json'] = convergence_json
        
        # 5. Save per-agent history
        if self.per_agent_history:
            agent_history_file = self.run_dir / "per_agent_history.json"
            with open(agent_history_file, 'w') as f:
                json.dump(self.per_agent_history, f, indent=2)
            saved_files['per_agent_history'] = agent_history_file
            
            # Also export per-agent as CSV
            for agent_id, history in self.per_agent_history.items():
                agent_csv = self.run_dir / f"agent_{agent_id}_history.csv"
                df = pd.DataFrame(history)
                df.to_csv(agent_csv, index=False)
        
        # 6. Save communication log
        if self.communication_log:
            comm_file = self.run_dir / "communication_log.csv"
            df = pd.DataFrame(self.communication_log)
            df.to_csv(comm_file, index=False)
            saved_files['communication'] = comm_file
        
        return saved_files
    
    def generate_summary_report(self) -> str:
        """
        Generate a human-readable summary report.
        
        Returns:
            Formatted summary text
        """
        lines = [
            "="*70,
            "FEDERATED LEARNING EXPERIMENT SUMMARY",
            "="*70,
        ]
        
        if self.metadata:
            lines.append(f"\nExperiment Timestamp: {self.metadata.timestamp}")
            lines.append(f"Number of Clients: {self.metadata.num_clients}")
            lines.append(f"FL Rounds: {self.metadata.num_rounds}")
            lines.append(f"Total Dataset Size: {self.metadata.dataset_size:,} samples")
            if self.metadata.notes:
                lines.append(f"Notes: {self.metadata.notes}")
        
        if self.pre_fl_metrics:
            lines.append("\n" + "-"*70)
            lines.append("PRE-FL BASELINE (Local Training)")
            lines.append("-"*70)
            lines.append(f"Mean Accuracy: {self.pre_fl_metrics.get('mean_accuracy', 'N/A'):.4f}")
            lines.append(f"Std Accuracy: {self.pre_fl_metrics.get('std_accuracy', 'N/A'):.4f}")
            lines.append(f"Mean F1 Score: {self.pre_fl_metrics.get('mean_f1_score', 'N/A'):.4f}")
        
        if self.fl_history:
            lines.append("\n" + "-"*70)
            lines.append("FEDERATED LEARNING CONVERGENCE")
            lines.append("-"*70)
            lines.append(f"Total Rounds Completed: {len(self.fl_history)}")
            
            if len(self.fl_history) > 0:
                first_round = self.fl_history[0]
                last_round = self.fl_history[-1]
                lines.append(f"Round 1 Accuracy: {first_round['accuracy']:.4f}")
                lines.append(f"Final Accuracy: {last_round['accuracy']:.4f}")
                
                improvement = last_round['accuracy'] - first_round['accuracy']
                lines.append(f"Total Improvement: {improvement:+.4f}")
        
        if self.post_fl_metrics:
            lines.append("\n" + "-"*70)
            lines.append("POST-FL EVALUATION")
            lines.append("-"*70)
            lines.append(f"Mean Accuracy: {self.post_fl_metrics.get('mean_accuracy', 'N/A'):.4f}")
            lines.append(f"Std Accuracy: {self.post_fl_metrics.get('std_accuracy', 'N/A'):.4f}")
            lines.append(f"Mean F1 Score: {self.post_fl_metrics.get('mean_f1_score', 'N/A'):.4f}")
        
        if self.pre_fl_metrics and self.post_fl_metrics:
            lines.append("\n" + "-"*70)
            lines.append("PRE-FL vs POST-FL IMPROVEMENT")
            lines.append("-"*70)
            acc_improvement = (
                self.post_fl_metrics.get('mean_accuracy', 0) -
                self.pre_fl_metrics.get('mean_accuracy', 0)
            )
            f1_improvement = (
                self.post_fl_metrics.get('mean_f1_score', 0) -
                self.pre_fl_metrics.get('mean_f1_score', 0)
            )
            lines.append(f"Accuracy Improvement: {acc_improvement:+.4f}")
            lines.append(f"F1 Score Improvement: {f1_improvement:+.4f}")
        
        lines.append("\n" + "="*70)
        lines.append(f"Results saved to: {self.run_dir}")
        lines.append("="*70 + "\n")
        
        return "\n".join(lines)
    
    @staticmethod
    def _serialize_metrics(metrics: Dict) -> Dict:
        """Convert metrics dict to JSON-serializable format."""
        serialized = {}
        for key, value in metrics.items():
            if isinstance(value, dict):
                serialized[key] = ResultsManager._serialize_metrics(value)
            elif isinstance(value, (np.ndarray, np.generic)):
                serialized[key] = float(value)
            elif isinstance(value, list) and len(value) > 0:
                if isinstance(value[0], (np.ndarray, np.generic)):
                    serialized[key] = [float(v) for v in value]
                else:
                    serialized[key] = value
            else:
                serialized[key] = value
        return serialized
    
    def get_run_directory(self) -> Path:
        """Get the directory where results are/will be saved."""
        return self.run_dir
