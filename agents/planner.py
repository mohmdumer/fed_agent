"""
Planning Module

Purpose:
--------
Implement multi-step planning for tool-using IoT agents.
The planner builds a dynamic escalation path that starts with a lightweight
tool and escalates only when uncertainty or risk is high.

Tool order convention:
- 0: stats
- 1: anomaly
- 2: classifier
- 3: api
"""

from typing import Any, Dict, List, Optional, TYPE_CHECKING

import numpy as np

from config import config

if TYPE_CHECKING:
    from agents.memory import AgentMemory


TOOL_STATS = 0
TOOL_ANOMALY = 1
TOOL_CLASSIFIER = 2
TOOL_API = 3
NUM_TOOLS = 4


class AgentPlanner:
    """
    Multi-step planner for agent decision making.

    This planner combines model tool probabilities with memory-derived signals
    (tool reliability, recent anomaly rate, and recent confidence) to build a
    dynamic sequence of tools for each sample.
    """

    def __init__(
        self,
        confidence_threshold: Optional[float] = None,
        escalation_threshold: Optional[float] = None,
        max_steps: Optional[int] = None,
        anomaly_trigger_threshold: float = 0.55,
        api_uncertainty_threshold: float = 0.45,
        uncertainty_margin: float = 0.15,
        min_reliability_for_chain: float = 0.35,
    ):
        """
        Initialize planner thresholds.

        Args:
            confidence_threshold: Minimum confidence for early stop.
            escalation_threshold: Risk threshold to escalate beyond stats.
            max_steps: Maximum tools to include in one plan.
            anomaly_trigger_threshold: Threshold to invoke classifier.
            api_uncertainty_threshold: Uncertainty threshold to use API tool.
            uncertainty_margin: Minimum top-2 probability margin.
            min_reliability_for_chain: Minimum reliability to trust a tool.
        """
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else config.confidence_threshold
        )
        self.escalation_threshold = (
            escalation_threshold
            if escalation_threshold is not None
            else config.escalation_threshold
        )
        self.max_steps = max(1, int(max_steps if max_steps is not None else config.planner_max_steps))

        self.anomaly_trigger_threshold = float(anomaly_trigger_threshold)
        self.api_uncertainty_threshold = float(api_uncertainty_threshold)
        self.uncertainty_margin = float(uncertainty_margin)
        self.min_reliability_for_chain = float(min_reliability_for_chain)

    def plan(
        self,
        tool_probabilities: np.ndarray,
        memory: Optional["AgentMemory"] = None,
        input_features: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Create a multi-step tool execution plan.

        Planning policy:
        1) Start from stats tool (lightweight).
        2) Escalate to anomaly tool when suspicious.
        3) Escalate to classifier when anomaly risk is high.
        4) Escalate to API tool when uncertainty remains high.

        Args:
            tool_probabilities: Softmax probabilities over tools.
            memory: Agent memory used to bias planning decisions.
            input_features: Optional feature vector/matrix (reserved for future).

        Returns:
            Dictionary containing planning metadata and step sequence.
        """
        del input_features

        probabilities = self._normalize_tool_probabilities(tool_probabilities)
        memory_snapshot = self._get_memory_snapshot(memory)
        adjusted_scores = self._blend_scores_with_memory(
            probabilities,
            memory_snapshot["reliabilities"],
        )

        primary_tool = int(np.argmax(adjusted_scores))
        # Fix B: Use raw model max probability for confidence checks.
        # The blended scores are used for tool ordering, but the model's
        # actual belief (before reliability blending) drives threshold
        # decisions so a confident model doesn't get falsely penalized.
        raw_max_confidence = float(np.max(probabilities))
        primary_confidence = raw_max_confidence
        sorted_scores = np.sort(adjusted_scores)
        top2_margin = float(sorted_scores[-1] - sorted_scores[-2])

        suspicion_score = self._compute_suspicion_score(adjusted_scores, memory_snapshot)
        uncertainty_score = self._compute_uncertainty_score(
            primary_confidence=primary_confidence,
            top2_margin=top2_margin,
            recent_confidence=memory_snapshot["recent_confidence"],
        )

        steps: List[int] = [TOOL_STATS]
        rationale: List[str] = ["start_with_stats"]

        requires_escalation = (
            suspicion_score >= self.escalation_threshold
            and primary_confidence < self.confidence_threshold
        )

        if requires_escalation and len(steps) < self.max_steps:
            anomaly_reliable = (
                memory_snapshot["reliabilities"][TOOL_ANOMALY] >= self.min_reliability_for_chain
            )
            anomaly_preferred = adjusted_scores[TOOL_ANOMALY] >= (adjusted_scores[TOOL_CLASSIFIER] - 0.05)

            if anomaly_reliable or anomaly_preferred:
                self._append_step(steps, TOOL_ANOMALY)
                rationale.append("escalate_to_anomaly")
            else:
                self._append_step(steps, TOOL_CLASSIFIER)
                rationale.append("skip_low_reliability_anomaly")

        classifier_signal = 0.6 * adjusted_scores[TOOL_CLASSIFIER] + 0.4 * suspicion_score
        if (
            classifier_signal >= self.anomaly_trigger_threshold
            and len(steps) < self.max_steps
        ):
            self._append_step(steps, TOOL_CLASSIFIER)
            rationale.append("escalate_to_classifier")

        # Fix C: Require multiple uncertainty signals to agree (AND)
        # before invoking the expensive API tool.
        api_should_run = (
            uncertainty_score >= self.api_uncertainty_threshold
            and top2_margin < self.uncertainty_margin
        )
        if api_should_run and len(steps) < self.max_steps:
            self._append_step(steps, TOOL_API)
            rationale.append("consult_api_for_disambiguation")

        return {
            "primary_tool": primary_tool,
            "steps": steps,
            "confidence": primary_confidence,
            "requires_escalation": len(steps) > 1,
            "num_steps": len(steps),
            "strategy": "sequential_escalation" if len(steps) > 1 else "single_tool",
            "scores": {
                "raw": probabilities.tolist(),
                "adjusted": adjusted_scores.tolist(),
                "suspicion": float(suspicion_score),
                "uncertainty": float(uncertainty_score),
                "top2_margin": float(top2_margin),
            },
            "memory_context": {
                "anomaly_rate": memory_snapshot["anomaly_rate"],
                "recent_confidence": memory_snapshot["recent_confidence"],
            },
            "rationale": rationale,
            "final_tool": steps[-1],
        }

    def should_use_ensemble(self, primary_confidence: float) -> bool:
        """Return True when confidence is too low for single-tool decision."""
        return primary_confidence < self.escalation_threshold

    def select_tools_for_ensemble(
        self,
        tool_probabilities: np.ndarray,
        num_tools: int = 2,
    ) -> List[int]:
        """Select top-k tools from the model probabilities."""
        probabilities = self._normalize_tool_probabilities(tool_probabilities)
        k = max(1, min(int(num_tools), NUM_TOOLS))
        top_indices = np.argsort(probabilities)[-k:][::-1]
        return [int(idx) for idx in top_indices]

    def plan_escalation(
        self,
        primary_result: Any,
        primary_tool_id: int,
        tool_probabilities: np.ndarray,
    ) -> Optional[int]:
        """
        Decide the next tool after observing a tool result.

        This method is useful for strict sequential execution loops.

        Args:
            primary_result: Tool output (scalar, tuple, or dict).
            primary_tool_id: Tool ID that produced the result.
            tool_probabilities: Tool probabilities for tie-break decisions.

        Returns:
            Next tool ID, or None when no further escalation is needed.
        """
        probabilities = self._normalize_tool_probabilities(tool_probabilities)
        prediction, confidence = self._extract_prediction_and_confidence(primary_result)

        if primary_tool_id == TOOL_STATS:
            if prediction == 1 or confidence >= self.escalation_threshold:
                return TOOL_ANOMALY
            return None

        if primary_tool_id == TOOL_ANOMALY:
            if prediction == 1 and confidence >= self.anomaly_trigger_threshold:
                return TOOL_CLASSIFIER
            if confidence < self.confidence_threshold:
                return TOOL_API
            return None

        if primary_tool_id == TOOL_CLASSIFIER:
            if confidence < self.confidence_threshold:
                return TOOL_API
            return None

        if primary_tool_id == TOOL_API:
            return None

        return int(np.argmax(probabilities))

    def get_execution_order(
        self,
        plan: Dict[str, Any],
        sequential: bool = False,
    ) -> List[int]:
        """
        Get execution order from a plan dictionary.

        Args:
            plan: Plan dictionary produced by plan().
            sequential: If True, return only the first planned step.

        Returns:
            Ordered list of tool IDs.
        """
        steps = [int(tool_id) for tool_id in plan.get("steps", [TOOL_STATS])]
        if not steps:
            steps = [TOOL_STATS]

        if sequential:
            return [steps[0]]

        return steps

    def _append_step(self, steps: List[int], tool_id: int) -> None:
        """Append tool to plan if absent and within max step budget."""
        if tool_id in steps:
            return
        if len(steps) >= self.max_steps:
            return
        steps.append(tool_id)

    def _normalize_tool_probabilities(self, tool_probabilities: np.ndarray) -> np.ndarray:
        """Normalize probability vector and enforce 4-tool shape."""
        probs = np.asarray(tool_probabilities, dtype=np.float32).reshape(-1)

        if probs.size < NUM_TOOLS:
            padded = np.zeros(NUM_TOOLS, dtype=np.float32)
            padded[:probs.size] = probs
            probs = padded
        elif probs.size > NUM_TOOLS:
            probs = probs[:NUM_TOOLS]

        total = float(np.sum(probs))
        if total <= 0.0 or not np.isfinite(total):
            return np.ones(NUM_TOOLS, dtype=np.float32) / float(NUM_TOOLS)

        return probs / total

    def _get_memory_snapshot(self, memory: Optional["AgentMemory"]) -> Dict[str, Any]:
        """Read planner-relevant memory signals with safe fallbacks."""
        default_reliability = {i: 0.5 for i in range(NUM_TOOLS)}

        if memory is None:
            return {
                "reliabilities": default_reliability,
                "anomaly_rate": 0.0,
                "recent_confidence": 0.5,
                "usage_distribution": {i: 0.25 for i in range(NUM_TOOLS)},
            }

        reliabilities = {}
        for tool_id in range(NUM_TOOLS):
            try:
                reliabilities[tool_id] = float(memory.get_tool_reliability(tool_id))
            except Exception:
                reliabilities[tool_id] = 0.5

        try:
            anomaly_rate = float(memory.get_anomaly_rate())
        except Exception:
            anomaly_rate = 0.0

        try:
            recent_confidence = float(memory.get_mean_confidence())
        except Exception:
            recent_confidence = 0.5

        try:
            usage_distribution = memory.get_usage_distribution()
        except Exception:
            usage_distribution = {i: 0.25 for i in range(NUM_TOOLS)}

        return {
            "reliabilities": reliabilities,
            "anomaly_rate": anomaly_rate,
            "recent_confidence": recent_confidence,
            "usage_distribution": usage_distribution,
        }

    def _blend_scores_with_memory(
        self,
        probabilities: np.ndarray,
        reliabilities: Dict[int, float],
    ) -> np.ndarray:
        """Blend model probabilities with tool reliability priors."""
        blended = probabilities.copy()
        for tool_id in range(NUM_TOOLS):
            reliability = float(reliabilities.get(tool_id, 0.5))
            blended[tool_id] = 0.8 * probabilities[tool_id] + 0.2 * reliability

        total = float(np.sum(blended))
        if total <= 0.0 or not np.isfinite(total):
            return np.ones(NUM_TOOLS, dtype=np.float32) / float(NUM_TOOLS)
        return blended / total

    def _compute_suspicion_score(
        self,
        adjusted_scores: np.ndarray,
        memory_snapshot: Dict[str, Any],
    ) -> float:
        """Compute a risk score that drives escalation beyond stats.

        Fix A: Only anomaly-detection tools (anomaly + API) contribute to
        the anomaly mass.  The classifier probability is a *classification*
        signal, not a risk signal, and including it inflated the score to
        >0.5 on virtually every sample.
        """
        anomaly_signal = float(
            adjusted_scores[TOOL_ANOMALY] + adjusted_scores[TOOL_API]
        )
        memory_anomaly_rate = float(memory_snapshot["anomaly_rate"])
        return float(0.50 * anomaly_signal + 0.50 * memory_anomaly_rate)

    def _compute_uncertainty_score(
        self,
        primary_confidence: float,
        top2_margin: float,
        recent_confidence: float,
    ) -> float:
        """Compute uncertainty score from model ambiguity and memory confidence."""
        confidence_uncertainty = 1.0 - float(primary_confidence)
        margin_uncertainty = 1.0 - float(np.clip(top2_margin, 0.0, 1.0))
        memory_uncertainty = 1.0 - float(np.clip(recent_confidence, 0.0, 1.0))

        return float(
            0.45 * confidence_uncertainty
            + 0.30 * margin_uncertainty
            + 0.25 * memory_uncertainty
        )

    def _extract_prediction_and_confidence(self, result: Any) -> tuple[int, float]:
        """Extract scalar prediction and confidence from heterogeneous tool outputs."""
        prediction = 0
        confidence = 0.5

        if isinstance(result, dict):
            raw_pred = result.get("prediction", 0)
            raw_conf = result.get("confidence", 0.5)
            prediction = self._safe_to_int(raw_pred)
            confidence = self._safe_to_float(raw_conf, default=0.5)
            return prediction, float(np.clip(confidence, 0.0, 1.0))

        if isinstance(result, tuple) and len(result) == 2:
            prediction = self._safe_to_int(result[0])
            confidence = self._safe_to_float(result[1], default=0.5)
            return prediction, float(np.clip(confidence, 0.0, 1.0))

        prediction = self._safe_to_int(result)
        return prediction, confidence

    def _safe_to_int(self, value: Any) -> int:
        """Convert scalar-like value into int with robust fallback."""
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value).reshape(-1)
            if arr.size == 0:
                return 0
            value = arr[0]
        try:
            return int(value)
        except Exception:
            return 0

    def _safe_to_float(self, value: Any, default: float = 0.5) -> float:
        """Convert scalar-like value into float with robust fallback."""
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value).reshape(-1)
            if arr.size == 0:
                return default
            value = arr[0]
        try:
            return float(value)
        except Exception:
            return default

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"AgentPlanner(confidence_th={self.confidence_threshold:.2f}, "
            f"escalation_th={self.escalation_threshold:.2f}, "
            f"max_steps={self.max_steps})"
        )
