"""
IoT Agent Implementation

Purpose:
--------
Main agent class that integrates all components:
- Perception (input processing)
- Tool selection model
- Memory/scratchpad
- Planner
- Executor (tool calls)
- Communicator (inter-agent)
- Local training capability

Features:
---------
- Complete agent decision cycle
- Local learning from client data
- Federated learning ready
- Tool usage tracking
- Communication support
"""

import numpy as np
import torch
from typing import Dict, Any, Tuple, Optional, List
from pathlib import Path

from config import config
from agents.tool_selector_model import ToolSelectorMLP, ToolSelectorTrainer
from agents.memory import AgentMemory
from agents.planner import AgentPlanner
from agents.executor import ToolExecutor
from agents.communicator import Communicator, AgentSummary
from preprocessing import generate_tool_labels_for_data


class IoTAgent:
    """
    Autonomous IoT agent with tool-using capability.
    
    Responsibilities:
    - Perceive network traffic
    - Decide which tool to use (via learned model)
    - Execute tools
    - Learn from outcomes
    - Collaborate with peers via federated learning
    - Maintain memory of experiences
    """
    
    def __init__(
        self,
        agent_id: int,
        num_features: int = None,
        hidden_dim: int = None,
        num_tools: int = 4,
    ):
        """
        Initialize agent.
        
        Args:
            agent_id: Unique agent ID
            num_features: Number of input features (default from config)
            hidden_dim: Model hidden dimension (default from config)
            num_tools: Number of tools (default 4)
        """
        self.agent_id = agent_id
        self.num_features = num_features or config.num_features
        self.num_tools = num_tools
        
        # Initialize components
        self.model = ToolSelectorMLP(
            input_dim=self.num_features,
            hidden_dim=hidden_dim or config.model_hidden_size,
            num_layers=config.model_num_layers,
            num_tools=num_tools,
            dropout=config.model_dropout,
            activation=config.model_activation,
        )
        
        self.trainer = ToolSelectorTrainer(
            self.model,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        
        self.memory = AgentMemory(max_size=config.memory_size)
        self.planner = AgentPlanner()
        self.executor = ToolExecutor(num_tools)
        self.communicator = Communicator(agent_id, config.enable_agent_communication)
        
        # Local data (for training)
        self.X_train = None
        self.y_train = None
        self.y_train_tools = None
        
        # Statistics
        self.local_training_history = []
    
    def perceive(self, X: np.ndarray) -> np.ndarray:
        """
        Perceive/process input (identity in this case).
        
        Args:
            X: Raw input features
        
        Returns:
            Processed features
        """
        # In practice, could include:
        # - normalization
        # - feature extraction
        # - anomaly preprocessing
        return X.astype(np.float32)
    
    def decide(
        self,
        X: np.ndarray,
        peer_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Decide which tool(s) to use (perception -> planning).
        
        Args:
            X: Input features
            peer_context: Optional peer communication insights
        
        Returns:
            Decision dictionary with selected tools
        """
        # Get model predictions
        with torch.no_grad():
            X_tensor = torch.from_numpy(X).float()
            if X_tensor.ndim == 1:
                X_tensor = X_tensor.unsqueeze(0)
            
            # Move tensor to same device as model
            device = next(self.model.parameters()).device
            X_tensor = X_tensor.to(device)
            
            logits, probabilities = self.model.forward_with_probabilities(X_tensor)
            probabilities = probabilities.cpu().numpy()

        # Integrate peer guidance before planning (no raw data exchange).
        guided_probabilities = self._apply_peer_guidance(probabilities[0], peer_context)
        
        # Plan based on probabilities and memory context
        plan = self.planner.plan(guided_probabilities, self.memory, X)
        plan['model_probabilities'] = probabilities[0].tolist()
        plan['guided_probabilities'] = guided_probabilities.tolist()
        plan['peer_context_used'] = bool(peer_context and peer_context.get('has_peer_context', False))
        
        return plan
    
    def plan(self, plan: Dict[str, Any]) -> List[int]:
        """
        Detailed planning (use planner component).
        
        Args:
            plan: High-level plan
        
        Returns:
            Execution order
        """
        # Keep backward-compatible behavior: execute all planned steps in order.
        return self.planner.get_execution_order(plan, sequential=False)
    
    def act(self, X: np.ndarray, tool_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """
        Execute selected tools.
        
        Args:
            X: Input features
            tool_ids: Which tools to execute
        
        Returns:
            Tool outputs as tool_id -> {prediction, confidence}
        """
        results = {}
        for tool_id in tool_ids:
            try:
                prediction, confidence = self.executor.execute(
                    tool_id, X, return_confidence=True
                )
                results[tool_id] = {
                    'prediction': prediction,
                    'confidence': confidence,
                }
            except Exception as e:
                print(f"Error executing tool {tool_id}: {e}")
                results[tool_id] = None
        
        return results
    
    def process(self, X: np.ndarray) -> Dict[str, Any]:
        """
        Complete processing cycle: perceive -> decide -> plan -> act.
        
        Args:
            X: Input features (N, D)
        
        Returns:
            Decision and execution results
        """
        # Perceive
        X_perceived = self.perceive(X)
        
        # Collect peer insights before decision step.
        peer_context = self.communicator.get_network_context()

        # Decide
        plan = self.decide(X_perceived, peer_context=peer_context)
        
        # Plan
        execution_order = self.plan(plan)
        
        # Act
        results = self.act(X_perceived, execution_order)

        # Update memory with each executed tool outcome
        for tool_id in execution_order:
            tool_result = results.get(tool_id)
            if not tool_result:
                continue

            prediction_scalar = self._to_scalar(tool_result.get('prediction', 0), default=0)
            confidence_scalar = self._to_scalar(tool_result.get('confidence', 0.5), default=0.5)
            self.update_memory(
                tool_id=tool_id,
                X=X_perceived,
                prediction=int(prediction_scalar),
                confidence=float(confidence_scalar),
                is_correct=None,
            )

        final_decision = self._fuse_tool_results(execution_order, results)

        # Store decision-level trace for memory-informed future planning.
        self.memory.record_decision(
            plan=plan,
            execution_order=execution_order,
            final_decision=final_decision,
        )
        
        return {
            'plan': plan,
            'results': results,
            'execution_order': execution_order,
            'final_decision': final_decision,
            'peer_context': peer_context,
        }

    def _apply_peer_guidance(
        self,
        probabilities: np.ndarray,
        peer_context: Optional[Dict[str, Any]],
    ) -> np.ndarray:
        """
        Bias model tool probabilities using peer summaries.

        Args:
            probabilities: Local tool probabilities from model.
            peer_context: Aggregated peer context from communicator.

        Returns:
            Updated probability vector normalized to sum to 1.
        """
        probs = np.asarray(probabilities, dtype=np.float32).reshape(-1)
        if probs.size < self.num_tools:
            padded = np.zeros(self.num_tools, dtype=np.float32)
            padded[:probs.size] = probs
            probs = padded
        elif probs.size > self.num_tools:
            probs = probs[:self.num_tools]

        if not peer_context or not peer_context.get('has_peer_context', False):
            total = float(np.sum(probs))
            if total <= 0.0:
                return np.ones(self.num_tools, dtype=np.float32) / float(self.num_tools)
            return probs / total

        recommended = peer_context.get('recommended_tools', {})
        peer_vector = np.array(
            [float(recommended.get(i, 1.0 / self.num_tools)) for i in range(self.num_tools)],
            dtype=np.float32,
        )
        peer_total = float(np.sum(peer_vector))
        if peer_total > 0.0:
            peer_vector = peer_vector / peer_total
        else:
            peer_vector = np.ones(self.num_tools, dtype=np.float32) / float(self.num_tools)

        # Blend local confidence with peer recommendations.
        network_conf = float(peer_context.get('network_confidence', 0.5))
        anomaly_rate = float(peer_context.get('network_anomaly_rate', 0.0))
        peer_weight = float(np.clip(0.15 + 0.35 * anomaly_rate + 0.25 * (1.0 - network_conf), 0.10, 0.55))

        blended = (1.0 - peer_weight) * probs + peer_weight * peer_vector
        total = float(np.sum(blended))
        if total <= 0.0:
            return np.ones(self.num_tools, dtype=np.float32) / float(self.num_tools)
        return blended / total

    def _fuse_tool_results(
        self,
        execution_order: List[int],
        results: Dict[int, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Fuse multi-step tool outputs into a final agent decision.

        Fusion rule:
        - Weighted voting by tool confidence.
        - Later tools in escalation chain get mild recency bonus.
        - Final tool in chain is reported as decision source.

        Args:
            execution_order: Ordered list of executed tools.
            results: Tool outputs from act().

        Returns:
            Dictionary with final prediction/confidence/source.
        """
        if not execution_order:
            return {
                'prediction': 0,
                'confidence': 0.0,
                'source_tool': None,
                'num_tools_used': 0,
            }

        weighted_votes: Dict[int, float] = {}
        valid_steps = 0
        last_valid_tool = None

        for step_idx, tool_id in enumerate(execution_order):
            result = results.get(tool_id)
            if result is None:
                continue

            prediction = int(self._to_scalar(result.get('prediction', 0), default=0))
            confidence = float(self._to_scalar(result.get('confidence', 0.5), default=0.5))
            confidence = float(np.clip(confidence, 0.0, 1.0))

            recency_bonus = 1.0 + 0.05 * step_idx
            vote = max(1e-6, confidence) * recency_bonus
            weighted_votes[prediction] = weighted_votes.get(prediction, 0.0) + vote

            valid_steps += 1
            last_valid_tool = tool_id

        if not weighted_votes:
            return {
                'prediction': 0,
                'confidence': 0.0,
                'source_tool': None,
                'num_tools_used': 0,
            }

        final_prediction = max(weighted_votes, key=weighted_votes.get)
        total_weight = sum(weighted_votes.values())
        final_confidence = weighted_votes[final_prediction] / max(total_weight, 1e-8)

        return {
            'prediction': int(final_prediction),
            'confidence': float(final_confidence),
            'source_tool': int(last_valid_tool) if last_valid_tool is not None else None,
            'num_tools_used': int(valid_steps),
            'vote_distribution': {int(k): float(v) for k, v in weighted_votes.items()},
        }

    def _to_scalar(self, value: Any, default: float = 0.0) -> float:
        """Convert scalar-like values (lists/arrays/scalars) into a float."""
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value).reshape(-1)
            if arr.size == 0:
                return float(default)
            value = arr[0]

        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)
    
    def update_memory(
        self,
        tool_id: int,
        X: np.ndarray,
        prediction: int,
        confidence: float,
        is_correct: bool = None,
    ) -> None:
        """
        Update agent memory with experience.
        
        Args:
            tool_id: Which tool was used
            X: Input features
            prediction: Tool output
            confidence: Model confidence
            is_correct: Whether prediction was correct
        """
        self.memory.store(tool_id, X, prediction, confidence, is_correct)
    
    def local_train(
        self,
        X_train: np.ndarray = None,
        y_train: np.ndarray = None,
        train_loader = None,
        epochs: int = None,
        batch_size: int = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        if epochs is None:
            epochs = config.local_epochs
        if batch_size is None:
            batch_size = config.batch_size
            
        if train_loader is None:
            if X_train is None or y_train is None:
                raise ValueError("Must provide either train_loader or both X_train and y_train")
            self.X_train = X_train
            self.y_train = y_train
            
            from torch.utils.data import TensorDataset, DataLoader
            import torch
            train_dataset = TensorDataset(
                torch.from_numpy(X_train).float(),
                torch.from_numpy(y_train).long(),
            )
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            num_samples = len(X_train)
        else:
            num_samples = len(train_loader.dataset)
            
        if verbose:
            print(f"\nAgent {self.agent_id}: Training tool selector on {num_samples} samples...")
            
        train_results = self.trainer.train(
            train_loader=train_loader,
            val_loader=None,
            epochs=epochs,
            verbose=verbose,
        )
        
        self.local_training_history.append(train_results)
        return train_results
    
    def get_model_weights(self) -> Dict[str, np.ndarray]:
        """
        Get model weights for federated learning.
        
        Returns:
            Dictionary of parameter_name -> weights
        """
        weights = {}
        for name, param in self.model.named_parameters():
            weights[name] = param.data.cpu().numpy()
        return weights
    
    def set_model_weights(self, weights: Dict[str, np.ndarray]) -> None:
        """
        Set model weights (from federated averaging).
        
        Args:
            weights: Dictionary of parameter_name -> weights
        """
        for name, param in self.model.named_parameters():
            if name in weights:
                param.data = torch.from_numpy(weights[name]).to(param.device)
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate agent on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels (raw class labels)
        
        Returns:
            Evaluation metrics
        """
        from sklearn.metrics import accuracy_score, f1_score
        
        # Generate tool labels
        y_test_tools = generate_tool_labels_for_data(y_test, verbose=False)
        
        # Get predictions
        predictions, _ = self.trainer.predict(X_test)
        
        accuracy = accuracy_score(y_test_tools, predictions)
        f1 = f1_score(y_test_tools, predictions, average='weighted', zero_division=0)
        
        return {
            'accuracy': float(accuracy),
            'f1_score': float(f1),
        }
    
    def communicate(self, timestamp: int) -> AgentSummary:
        """
        Create and broadcast communication summary.
        
        Args:
            timestamp: Current time step
        
        Returns:
            Summary sent
        """
        summary = self.communicator.create_summary(
            timestamp=timestamp,
            anomaly_rate=self.memory.get_anomaly_rate(),
            normal_count=self.memory.tool_usage_counts.get(0, 0),
            anomaly_count=self.memory.tool_usage_counts.get(1, 0),
            tool_preferences=self.memory.get_usage_distribution(),
            mean_confidence=self.memory.get_mean_confidence(),
            num_experiences=len(self.memory),
        )
        
        self.communicator.broadcast_summary(summary)
        return summary
    
    def receive_communication(self, summary: AgentSummary) -> None:
        """
        Receive communication from peer.
        
        Args:
            summary: Summary from another agent
        """
        self.communicator.receive_summary(summary)
    
    def save(self, directory: str = None) -> None:
        """Save agent state."""
        if directory is None:
            directory = Path(config.checkpoint_dir) / f"agent_{self.agent_id}"
        
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.trainer.save(str(directory / "model.pt"))
        
        # Save tools
        self.executor.save_all_tools(str(directory / "tools"))
        
        print(f"Saved Agent {self.agent_id} to {directory}")
    
    def load(self, directory: str = None) -> None:
        """Load agent state."""
        if directory is None:
            directory = Path(config.checkpoint_dir) / f"agent_{self.agent_id}"
        
        directory = Path(directory)
        
        # Load model
        model_path = directory / "model.pt"
        if model_path.exists():
            self.trainer.load(str(model_path))
        
        # Load tools
        tools_dir = directory / "tools"
        if tools_dir.exists():
            self.executor.load_all_tools(str(tools_dir))
        
        print(f"Loaded Agent {self.agent_id} from {directory}")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get agent summary."""
        return {
            'agent_id': self.agent_id,
            'memory_size': len(self.memory),
            'training_history_len': len(self.local_training_history),
            'memory_summary': self.memory.get_summary(),
            'communication_stats': self.communicator.get_stats(),
        }
    
    def __repr__(self) -> str:
        """String representation."""
        return (f"IoTAgent(id={self.agent_id}, "
                f"features={self.num_features}, "
                f"tools={self.num_tools})")
