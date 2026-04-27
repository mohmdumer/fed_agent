"""
Ablation Experiments for Federated Multi-Agent IoT System.

Runs and compares the following variants:
1) full_system: planning + memory + communication + FL
2) without_memory
3) without_planning
4) without_communication
5) without_fl
6) direct_classifier_baseline

Metrics reported per variant:
- accuracy
- f1_score
- tool_selection_accuracy
- communication_cost_bytes
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Optional


import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from config import config
from preprocessing import (
    create_client_splits,
    generate_tool_labels_for_data,
    load_nbaiot_dataset,
    preprocess_nbaiot_data,
)
from training.train_local import create_agents, train_all_agents_local
from training.train_tools import train_and_save_tools


@dataclass
class VariantSpec:
    """Configuration for one ablation variant."""

    name: str
    use_memory: bool
    use_planning: bool
    use_communication: bool
    use_fl: bool
    direct_classifier_baseline: bool = False


class NeutralMemory:
    """No-op memory used for the without_memory variant."""

    def __init__(self) -> None:
        self.tool_usage_counts = {i: 0 for i in range(4)}

    def store(self, tool_id: int, input_features: np.ndarray, output: Any, confidence: float, is_correct: Optional[bool] = None) -> None:
        del input_features, output, confidence, is_correct
        self.tool_usage_counts[int(tool_id)] = self.tool_usage_counts.get(int(tool_id), 0) + 1

    def record_decision(self, plan: Dict[str, Any], execution_order: List[int], final_decision: Dict[str, Any]) -> None:
        del plan, execution_order, final_decision

    def get_tool_reliability(self, tool_id: int) -> float:
        del tool_id
        return 0.5

    def get_anomaly_rate(self, window: int = 20) -> float:
        del window
        return 0.0

    def get_mean_confidence(self, tool_id: Optional[int] = None, window: int = 10) -> float:
        del tool_id, window
        return 0.5

    def get_usage_distribution(self) -> Dict[int, float]:
        return {i: 0.25 for i in range(4)}

    def get_summary(self) -> Dict[str, Any]:
        return {
            "total_experiences": 0,
            "tool_usage": self.tool_usage_counts.copy(),
            "tool_reliabilities": {i: 0.5 for i in range(4)},
            "recent_anomaly_rate": 0.0,
            "mean_confidence": 0.5,
        }

    def __len__(self) -> int:
        return 0


def get_variant_specs() -> List[VariantSpec]:
    """Return all ablation variants."""
    return [
        VariantSpec("full_system", use_memory=True, use_planning=True, use_communication=True, use_fl=True),
        VariantSpec("without_memory", use_memory=False, use_planning=True, use_communication=True, use_fl=True),
        VariantSpec("without_planning", use_memory=True, use_planning=False, use_communication=True, use_fl=True),
        VariantSpec("without_communication", use_memory=True, use_planning=True, use_communication=False, use_fl=True),
        VariantSpec("without_fl", use_memory=True, use_planning=True, use_communication=True, use_fl=False),
        VariantSpec(
            "direct_classifier_baseline",
            use_memory=False,
            use_planning=False,
            use_communication=False,
            use_fl=False,
            direct_classifier_baseline=True,
        ),
    ]


def ensure_tools_trained() -> None:
    pass

def prepare_data() -> Dict[str, Any]:
    from preprocessing.data_loader import get_client_dataloaders, get_num_features
    # We will just fetch loaders directly in run_variant, 
    # but we need num_features to build agents
    return {"num_features": get_num_features()}


def build_agents_for_variant(spec: VariantSpec) -> List[Any]:
    """Create agents and apply variant-specific toggles."""
    from agents.iot_agent import IoTAgent
    from training.train_tools import load_trained_tools
    
    # Load tools ONCE and share among all agents
    shared_tools = load_trained_tools()
    
    agents = []
    for agent_id in range(1, config.num_clients + 1):
        agent = IoTAgent(agent_id=agent_id)
        for tool_id, tool in shared_tools.items():
            agent.executor.register_tool(tool_id, tool)
        
        agent.communicator.enabled = spec.use_communication
        if not spec.use_memory:
            agent.memory = NeutralMemory()
        agents.append(agent)

    return agents


def run_fedavg_rounds(
    agents: List[Any],
    client_loaders: Dict[int, Any],
    num_rounds: int,
) -> None:
    """Run simple FedAvg over agent tool-selector models using DataLoaders."""
    if not agents:
        return

    for _ in range(num_rounds):
        sample_counts = []

        # Local updates
        for agent in agents:
            client_id = agent.agent_id
            if client_id not in client_loaders:
                sample_counts.append(0)
                continue

            train_loader = client_loaders[client_id]["train"]
            sample_counts.append(len(train_loader.dataset))

            agent.local_train(
                train_loader=train_loader,
                epochs=config.local_epochs,
                verbose=False,
            )

        total_samples = sum(sample_counts)
        if total_samples <= 0:
            continue

        all_weights = [agent.get_model_weights() for agent in agents]
        param_names = list(all_weights[0].keys())
        aggregated_weights: Dict[str, np.ndarray] = {}

        for param_name in param_names:
            weighted_sum = np.zeros_like(all_weights[0][param_name])
            for idx, agent_weights in enumerate(all_weights):
                if sample_counts[idx] <= 0:
                    continue
                weight = sample_counts[idx] / total_samples
                weighted_sum += weight * agent_weights[param_name]
            aggregated_weights[param_name] = weighted_sum

        for agent in agents:
            agent.set_model_weights(aggregated_weights)


def broadcast_peer_summaries(agents: List[Any], timestamp: int) -> None:
    """Broadcast lightweight summaries between all agents."""
    summaries = []
    for agent in agents:
        if not agent.communicator.enabled:
            continue
        summaries.append(agent.communicate(timestamp=timestamp))

    for receiver in agents:
        if not receiver.communicator.enabled:
            continue
        for summary in summaries:
            if summary.agent_id == receiver.agent_id:
                continue
            receiver.receive_communication(summary)


def _to_scalar(value: Any, default: float = 0.0) -> float:
    """Convert scalar-like arrays to a float."""
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value).reshape(-1)
        if arr.size == 0:
            return float(default)
        value = arr[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def run_single_inference(
    agent: Any,
    x_sample: np.ndarray,
    spec: VariantSpec,
) -> Dict[str, Any]:
    """Run one inference according to ablation variant behavior."""
    x_input = agent.perceive(x_sample)

    if spec.direct_classifier_baseline:
        pred_raw, conf_raw = agent.executor.execute(2, x_input, return_confidence=True)
        prediction = int(_to_scalar(pred_raw, default=0.0))
        confidence = float(np.clip(_to_scalar(conf_raw, default=0.5), 0.0, 1.0))
        return {
            "prediction": prediction,
            "confidence": confidence,
            "selected_tool": 2,
            "num_tools_used": 1,
        }

    if not spec.use_planning:
        with torch.no_grad():
            x_tensor = torch.from_numpy(x_input).float()
            if x_tensor.ndim == 1:
                x_tensor = x_tensor.unsqueeze(0)
            _, probabilities = agent.model.forward_with_probabilities(x_tensor)
            probs = probabilities.cpu().numpy()[0]

        peer_context = agent.communicator.get_network_context() if spec.use_communication else None
        guided_probs = agent._apply_peer_guidance(probs, peer_context)
        selected_tool = int(np.argmax(guided_probs))

        pred_raw, conf_raw = agent.executor.execute(selected_tool, x_input, return_confidence=True)
        prediction = int(_to_scalar(pred_raw, default=0.0))
        confidence = float(np.clip(_to_scalar(conf_raw, default=0.5), 0.0, 1.0))

        agent.update_memory(
            tool_id=selected_tool,
            X=x_input,
            prediction=prediction,
            confidence=confidence,
            is_correct=None,
        )

        return {
            "prediction": prediction,
            "confidence": confidence,
            "selected_tool": selected_tool,
            "num_tools_used": 1,
        }

    out = agent.process(x_input)
    final_decision = out["final_decision"]

    return {
        "prediction": int(_to_scalar(final_decision.get("prediction", 0), default=0.0)),
        "confidence": float(np.clip(_to_scalar(final_decision.get("confidence", 0.0), default=0.0), 0.0, 1.0)),
        "selected_tool": int(out["plan"].get("primary_tool", 0)),
        "num_tools_used": int(final_decision.get("num_tools_used", len(out.get("execution_order", [])))),
    }


def evaluate_variant(
    agents: List[Any],
    global_test_loader: Any,
    spec: VariantSpec,
    max_eval_samples: int,
    communication_frequency: int,
) -> Dict[str, Any]:
    """Evaluate one variant using a test DataLoader."""
    y_pred_binary: List[int] = []
    y_pred_tools: List[int] = []
    tools_used_counts: List[int] = []
    
    y_true_binary: List[int] = []
    y_true_tools: List[int] = []

    samples_processed = 0
    
    for batch_x, batch_y in global_test_loader:
        if samples_processed >= max_eval_samples:
            break
            
        batch_y_numpy = batch_y.numpy()
        batch_x_numpy = batch_x.numpy()
        batch_y_tools = generate_tool_labels_for_data(batch_y_numpy, verbose=False)
        
        for i in range(len(batch_x_numpy)):
            if samples_processed >= max_eval_samples:
                break
                
            # Track true labels per sample
            y_true_binary.append(1 if batch_y_numpy[i] > 0 else 0)
            y_true_tools.append(int(batch_y_tools[i]))
                
            idx = samples_processed
            if spec.use_communication and communication_frequency > 0 and idx % communication_frequency == 0:
                broadcast_peer_summaries(agents, timestamp=idx)
    
            agent = agents[idx % len(agents)]
            x_sample = batch_x_numpy[i:i+1]
    
            inference = run_single_inference(agent, x_sample, spec)
            prediction = int(inference["prediction"])
    
            y_pred_binary.append(1 if prediction > 0 else 0)
            y_pred_tools.append(int(inference["selected_tool"]))
            tools_used_counts.append(int(inference["num_tools_used"]))
            
            samples_processed += 1

    accuracy = accuracy_score(y_true_binary, y_pred_binary)
    f1 = f1_score(y_true_binary, y_pred_binary, average="binary", zero_division=0)
    tool_selection_accuracy = accuracy_score(y_true_tools, y_pred_tools)

    communication_cost_bytes = 0
    for agent in agents:
        cost = agent.communicator.get_communication_cost()
        communication_cost_bytes += int(cost.get("bytes_total", 0))

    return {
        "variant": spec.name,
        "num_eval_samples": samples_processed,
        "accuracy": float(accuracy),
        "f1_score": float(f1),
        "tool_selection_accuracy": float(tool_selection_accuracy),
        "communication_cost_bytes": int(communication_cost_bytes),
        "avg_tools_used_per_sample": float(np.mean(tools_used_counts)) if tools_used_counts else 0.0,
        "escalation_rate": float(np.mean(np.array(tools_used_counts) > 1)) if tools_used_counts else 0.0,
    }


def run_variant(
    spec: VariantSpec,
    data: Dict[str, Any],
    num_fl_rounds: int,
    max_eval_samples: int,
    communication_frequency: int,
) -> Dict[str, Any]:
    """Train/evaluate one ablation variant using DataLoaders."""
    from preprocessing.data_loader import get_client_dataloaders, load_all_client_splits
    from torch.utils.data import ConcatDataset, DataLoader
    
    # Setup DataLoaders for clients
    client_loaders = {}
    test_datasets = []
    
    client_ids = load_all_client_splits()
    for cid in client_ids:
        train_loader, val_loader, test_loader = get_client_dataloaders(
            cid, batch_size=config.batch_size,
            max_train_rows=10000, max_test_rows=2000,
        )
        client_loaders[int(cid.split("_")[1])] = {
            "train": train_loader,
            "val": val_loader,
            "test": test_loader
        }
        test_datasets.append(test_loader.dataset)
        
    global_test_loader = DataLoader(ConcatDataset(test_datasets), batch_size=64, shuffle=False)

    agents = build_agents_for_variant(spec)

    if not spec.direct_classifier_baseline:
        # Pre-train locally
        for agent in agents:
            if agent.agent_id in client_loaders:
                agent.local_train(train_loader=client_loaders[agent.agent_id]["train"], verbose=False)

        if spec.use_fl:
            run_fedavg_rounds(agents, client_loaders, num_rounds=num_fl_rounds)

    metrics = evaluate_variant(
        agents=agents,
        global_test_loader=global_test_loader,
        spec=spec,
        max_eval_samples=max_eval_samples,
        communication_frequency=communication_frequency,
    )

    return metrics


def save_results(results: List[Dict[str, Any]], output_dir: str) -> Dict[str, str]:
    """Save ablation results to JSON and CSV."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "ablation_results.json"
    csv_path = out_dir / "ablation_results.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    fieldnames = [
        "variant",
        "num_eval_samples",
        "accuracy",
        "f1_score",
        "tool_selection_accuracy",
        "communication_cost_bytes",
        "avg_tools_used_per_sample",
        "escalation_rate",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key) for key in fieldnames})

    return {
        "json": str(json_path),
        "csv": str(csv_path),
    }


def print_results_table(results: List[Dict[str, Any]]) -> None:
    """Print a compact ablation summary table."""
    print("\n" + "=" * 110)
    print("ABLATION RESULTS")
    print("=" * 110)
    header = (
        f"{'Variant':30s} "
        f"{'Accuracy':>10s} "
        f"{'F1':>10s} "
        f"{'ToolSelAcc':>12s} "
        f"{'CommBytes':>12s} "
        f"{'AvgTools':>10s} "
        f"{'EscRate':>10s}"
    )
    print(header)
    print("-" * 110)

    for row in results:
        print(
            f"{row['variant']:30s} "
            f"{row['accuracy']:10.4f} "
            f"{row['f1_score']:10.4f} "
            f"{row['tool_selection_accuracy']:12.4f} "
            f"{row['communication_cost_bytes']:12d} "
            f"{row['avg_tools_used_per_sample']:10.4f} "
            f"{row['escalation_rate']:10.4f}"
        )

    print("=" * 110)


def run_ablation_experiments(
    num_fl_rounds: Optional[int] = None,
    max_eval_samples: int = 2000,
    communication_frequency: Optional[int] = None,
    output_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Run full ablation suite and return metrics list."""
    if num_fl_rounds is None:
        num_fl_rounds = config.num_rounds
    if communication_frequency is None:
        communication_frequency = config.communication_frequency
    if output_dir is None:
        output_dir = str(Path(config.log_dir) / "ablation")

    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    print("\nLoading datasets for ablation...")
    data = prepare_data()
    ensure_tools_trained()

    results: List[Dict[str, Any]] = []
    for spec in get_variant_specs():
        print(f"\nRunning variant: {spec.name}")
        variant_result = run_variant(
            spec=spec,
            data=data,
            num_fl_rounds=num_fl_rounds,
            max_eval_samples=max_eval_samples,
            communication_frequency=communication_frequency,
        )
        results.append(variant_result)

    print_results_table(results)
    paths = save_results(results, output_dir=output_dir)
    print(f"\nSaved ablation JSON: {paths['json']}")
    print(f"Saved ablation CSV:  {paths['csv']}")

    return results


def parse_args() -> argparse.Namespace:
    """CLI argument parser."""
    parser = argparse.ArgumentParser(description="Run ablation experiments for the agentic FL IoT system")
    parser.add_argument("--fl-rounds", type=int, default=config.num_rounds, help="FL rounds for variants that use FL")
    parser.add_argument("--max-eval-samples", type=int, default=2000, help="Number of test samples per variant")
    parser.add_argument("--communication-frequency", type=int, default=config.communication_frequency, help="Broadcast interval during evaluation")
    parser.add_argument("--output-dir", type=str, default=str(Path(config.log_dir) / "ablation"), help="Directory to save ablation outputs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ablation_experiments(
        num_fl_rounds=args.fl_rounds,
        max_eval_samples=args.max_eval_samples,
        communication_frequency=args.communication_frequency,
        output_dir=args.output_dir,
    )
