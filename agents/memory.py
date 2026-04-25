"""
Agent Memory Module

Purpose:
--------
Implement a meaningful scratchpad for agentic decisions.

This memory tracks:
- last selected tool
- tool success rates (explicit and confidence-proxy)
- recent anomaly scores
- recent confidence values
- recent decision history
"""

from collections import deque
from typing import Any, Deque, Dict, List, Optional

import numpy as np


NUM_TOOLS = 4


class AgentMemory:
    """
    Agent scratchpad/memory for planning and decision support.

    Notes:
    - When labels are unavailable online, confidence is used as a soft proxy
      for success so memory can still influence planning.
    - Public methods from the previous implementation are preserved for
      compatibility with the existing pipeline.
    """

    def __init__(
        self,
        max_size: int = 100,
        decision_history_size: int = 25,
        ema_alpha: float = 0.2,
    ):
        """
        Initialize memory.

        Args:
            max_size: Maximum experience buffer size.
            decision_history_size: Maximum decision-history entries.
            ema_alpha: Smoothing factor for success-rate EMA.
        """
        self.max_size = max_size
        self.ema_alpha = float(np.clip(ema_alpha, 0.01, 0.99))

        # Experience buffer (per-tool execution observations)
        self.buffer: Deque[Dict[str, Any]] = deque(maxlen=max_size)

        # Dedicated scratchpad buffers
        self.recent_anomaly_scores: Deque[float] = deque(maxlen=max_size)
        self.recent_confidence_values: Deque[float] = deque(maxlen=max_size)
        self.decision_history: Deque[Dict[str, Any]] = deque(maxlen=decision_history_size)

        # Tool-level statistics
        self.tool_usage_counts = {i: 0 for i in range(NUM_TOOLS)}
        self.tool_success_counts = {i: 0 for i in range(NUM_TOOLS)}
        self.tool_total_counts = {i: 0 for i in range(NUM_TOOLS)}
        self.tool_success_ema = {i: 0.5 for i in range(NUM_TOOLS)}
        self.tool_confidence_sum = {i: 0.0 for i in range(NUM_TOOLS)}

        # Global counters
        self.anomaly_count = 0
        self.normal_count = 0
        self.total_observations = 0
        self.last_selected_tool: Optional[int] = None

    def store(
        self,
        tool_id: int,
        input_features: np.ndarray,
        output: Any,
        confidence: float,
        is_correct: Optional[bool] = None,
    ) -> None:
        """
        Store a tool execution observation.

        Args:
            tool_id: Executed tool ID.
            input_features: Input sample/features for context stats.
            output: Tool output (label/score).
            confidence: Tool confidence in [0, 1] expected.
            is_correct: Optional correctness flag when ground truth is available.
        """
        tool_id = int(np.clip(tool_id, 0, NUM_TOOLS - 1))
        confidence_value = float(np.clip(self._to_scalar(confidence, default=0.5), 0.0, 1.0))
        output_scalar = self._to_scalar(output, default=0.0)

        anomaly_score = self._infer_anomaly_score(output_scalar)
        if anomaly_score >= 0.5:
            self.anomaly_count += 1
        else:
            self.normal_count += 1

        if is_correct is None:
            success_signal = confidence_value
        else:
            success_signal = 1.0 if bool(is_correct) else 0.0

        entry = {
            'tool_id': tool_id,
            'input_mean': float(np.mean(input_features)),
            'input_std': float(np.std(input_features)),
            'output': output,
            'output_scalar': float(output_scalar),
            'confidence': float(confidence_value),
            'anomaly_score': float(anomaly_score),
            'is_correct': is_correct,
            'success_signal': float(success_signal),
            'index': self.total_observations,
        }
        self.buffer.append(entry)

        self.recent_anomaly_scores.append(float(anomaly_score))
        self.recent_confidence_values.append(float(confidence_value))
        self.last_selected_tool = tool_id
        self.total_observations += 1

        self.tool_usage_counts[tool_id] += 1
        self.tool_total_counts[tool_id] += 1
        self.tool_confidence_sum[tool_id] += confidence_value

        if success_signal >= 0.5:
            self.tool_success_counts[tool_id] += 1

        self.tool_success_ema[tool_id] = (
            (1.0 - self.ema_alpha) * self.tool_success_ema[tool_id]
            + self.ema_alpha * success_signal
        )

    def record_decision(
        self,
        plan: Dict[str, Any],
        execution_order: List[int],
        final_decision: Dict[str, Any],
    ) -> None:
        """
        Record final decision-level context in history buffer.

        Args:
            plan: Planner output dictionary.
            execution_order: Ordered tools used for this sample.
            final_decision: Fused final decision dictionary.
        """
        decision_entry = {
            'index': self.total_observations,
            'execution_order': [int(t) for t in execution_order],
            'num_tools_used': int(len(execution_order)),
            'final_prediction': int(self._to_scalar(final_decision.get('prediction', 0), default=0.0)),
            'final_confidence': float(
                np.clip(self._to_scalar(final_decision.get('confidence', 0.0), default=0.0), 0.0, 1.0)
            ),
            'source_tool': final_decision.get('source_tool'),
            'requires_escalation': bool(plan.get('requires_escalation', False)),
            'strategy': plan.get('strategy', 'unknown'),
        }
        self.decision_history.append(decision_entry)

    def get_tool_reliability(self, tool_id: int) -> float:
        """
        Get reliability score for a tool.

        Reliability combines empirical success ratio and EMA signal so that
        memory still adapts even when explicit labels are not always present.
        """
        tool_id = int(np.clip(tool_id, 0, NUM_TOOLS - 1))
        usage = self.tool_total_counts[tool_id]

        if usage == 0:
            return 0.5

        empirical_success = self.tool_success_counts[tool_id] / max(usage, 1)
        ema_success = self.tool_success_ema[tool_id]
        return float(np.clip(0.6 * empirical_success + 0.4 * ema_success, 0.0, 1.0))

    def get_tool_success_rates(self) -> Dict[int, float]:
        """Return reliability score per tool."""
        return {tool_id: self.get_tool_reliability(tool_id) for tool_id in range(NUM_TOOLS)}

    def get_last_selected_tool(self) -> Optional[int]:
        """Return most recently selected tool, if available."""
        return self.last_selected_tool

    def get_recent_tools(self, k: int = 5) -> List[int]:
        """Get last k selected tools."""
        if k <= 0:
            return []
        return [entry['tool_id'] for entry in list(self.buffer)[-k:]]

    def get_mean_confidence(self, tool_id: Optional[int] = None, window: int = 10) -> float:
        """
        Get mean confidence from recent entries.

        Args:
            tool_id: Optional tool filter.
            window: Number of recent entries to consider.
        """
        if window <= 0:
            return 0.5

        if tool_id is None:
            values = list(self.recent_confidence_values)[-window:]
            if not values:
                return 0.5
            return float(np.mean(values))

        tool_id = int(np.clip(tool_id, 0, NUM_TOOLS - 1))
        recent = list(self.buffer)[-window:]
        filtered = [entry['confidence'] for entry in recent if entry['tool_id'] == tool_id]
        if not filtered:
            return 0.5
        return float(np.mean(filtered))

    def get_recent_confidence_values(self, window: int = 20) -> List[float]:
        """Return recent confidence values."""
        if window <= 0:
            return []
        return [float(v) for v in list(self.recent_confidence_values)[-window:]]

    def get_anomaly_rate(self, window: int = 20) -> float:
        """Get recent anomaly rate from anomaly score buffer."""
        if window <= 0:
            return 0.0
        recent_scores = list(self.recent_anomaly_scores)[-window:]
        if not recent_scores:
            return 0.0
        return float(np.mean(recent_scores))

    def get_recent_anomaly_scores(self, window: int = 20) -> List[float]:
        """Return recent anomaly score values."""
        if window <= 0:
            return []
        return [float(v) for v in list(self.recent_anomaly_scores)[-window:]]

    def get_usage_distribution(self) -> Dict[int, float]:
        """Get normalized tool usage distribution."""
        total = sum(self.tool_usage_counts.values())
        if total == 0:
            return {i: 1.0 / NUM_TOOLS for i in range(NUM_TOOLS)}
        return {i: self.tool_usage_counts[i] / total for i in range(NUM_TOOLS)}

    def get_recent_decisions(self, k: int = 5) -> List[Dict[str, Any]]:
        """Return last k decision-history entries."""
        if k <= 0:
            return []
        return list(self.decision_history)[-k:]

    def get_summary(self) -> Dict[str, Any]:
        """Get compact memory summary for diagnostics/communication."""
        return {
            'total_experiences': len(self.buffer),
            'total_observations': self.total_observations,
            'last_selected_tool': self.last_selected_tool,
            'tool_usage': self.tool_usage_counts.copy(),
            'tool_reliabilities': self.get_tool_success_rates(),
            'recent_anomaly_rate': self.get_anomaly_rate(),
            'recent_anomaly_scores': self.get_recent_anomaly_scores(window=10),
            'mean_confidence': self.get_mean_confidence(),
            'recent_confidence_values': self.get_recent_confidence_values(window=10),
            'decision_history_size': len(self.decision_history),
        }

    def clear(self) -> None:
        """Clear all memory buffers and counters."""
        self.buffer.clear()
        self.recent_anomaly_scores.clear()
        self.recent_confidence_values.clear()
        self.decision_history.clear()

        self.tool_usage_counts = {i: 0 for i in range(NUM_TOOLS)}
        self.tool_success_counts = {i: 0 for i in range(NUM_TOOLS)}
        self.tool_total_counts = {i: 0 for i in range(NUM_TOOLS)}
        self.tool_success_ema = {i: 0.5 for i in range(NUM_TOOLS)}
        self.tool_confidence_sum = {i: 0.0 for i in range(NUM_TOOLS)}

        self.anomaly_count = 0
        self.normal_count = 0
        self.total_observations = 0
        self.last_selected_tool = None

    def _infer_anomaly_score(self, output_scalar: float) -> float:
        """Infer anomaly score from output value using project label conventions."""
        # Convention in this project: 0 = normal, >0 = anomaly/attack.
        return 1.0 if float(output_scalar) > 0.0 else 0.0

    def _to_scalar(self, value: Any, default: float = 0.0) -> float:
        """Convert scalar-like values to float safely."""
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value).reshape(-1)
            if arr.size == 0:
                return float(default)
            value = arr[0]

        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    def __len__(self) -> int:
        """Get number of stored execution experiences."""
        return len(self.buffer)

    def __repr__(self) -> str:
        """String representation."""
        used_tools = len([count for count in self.tool_usage_counts.values() if count > 0])
        return (
            f"AgentMemory(size={len(self.buffer)}/{self.max_size}, "
            f"tools_used={used_tools}, "
            f"last_tool={self.last_selected_tool})"
        )
