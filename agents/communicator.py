"""
Communicator Module

Purpose:
--------
Enable lightweight inter-agent communication without sharing raw data.
Agents exchange compact summaries only:
- anomaly rate
- preferred tool distribution
- average confidence

No raw feature vectors or labels are transmitted.
"""

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Union

import numpy as np


NUM_TOOLS = 4


@dataclass
class AgentSummary:
    """Privacy-preserving summary sent between agents."""

    agent_id: int
    timestamp: int
    anomaly_rate: float
    normal_count: int
    anomaly_count: int
    tool_preferences: Dict[int, float]
    mean_confidence: float
    num_experiences: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert summary to transport-safe dictionary."""
        data = asdict(self)
        data["tool_preferences"] = {
            int(tool_id): float(score)
            for tool_id, score in self.tool_preferences.items()
        }
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentSummary":
        """Create summary from dictionary payload."""
        payload = dict(data)
        tool_preferences = payload.get("tool_preferences", {})
        payload["tool_preferences"] = {
            int(tool_id): float(score)
            for tool_id, score in tool_preferences.items()
        }
        return cls(**payload)


class Communicator:
    """Handles summary broadcast/receive and peer insight aggregation."""

    def __init__(
        self,
        agent_id: int,
        enable_communication: bool = True,
        max_history_per_peer: int = 100,
    ):
        """
        Initialize communicator.

        Args:
            agent_id: This agent's ID.
            enable_communication: Whether communication is enabled.
            max_history_per_peer: Max summaries kept per peer.
        """
        self.agent_id = int(agent_id)
        self.enabled = bool(enable_communication)
        self.max_history_per_peer = int(max(1, max_history_per_peer))

        self.message_history: List[AgentSummary] = []
        self.received_messages: Dict[int, List[AgentSummary]] = {}

        self.communication_cost_bytes_sent: int = 0
        self.communication_cost_bytes_received: int = 0

    def create_summary(
        self,
        timestamp: int,
        anomaly_rate: float,
        normal_count: int,
        anomaly_count: int,
        tool_preferences: Dict[int, float],
        mean_confidence: float,
        num_experiences: int,
    ) -> AgentSummary:
        """Create local summary packet for broadcast."""
        return AgentSummary(
            agent_id=self.agent_id,
            timestamp=int(timestamp),
            anomaly_rate=float(np.clip(anomaly_rate, 0.0, 1.0)),
            normal_count=int(max(0, normal_count)),
            anomaly_count=int(max(0, anomaly_count)),
            tool_preferences=self._normalize_tool_preferences(tool_preferences),
            mean_confidence=float(np.clip(mean_confidence, 0.0, 1.0)),
            num_experiences=int(max(0, num_experiences)),
        )

    def broadcast_summary(self, summary: AgentSummary) -> Dict[str, Any]:
        """
        Broadcast summary to peers.

        Returns a payload dictionary to simplify integration with external
        transport layers or simulation loops.
        """
        if not self.enabled:
            return {}

        self.message_history.append(summary)
        payload = summary.to_dict()
        self.communication_cost_bytes_sent += self._estimate_payload_size(payload)
        return payload

    def broadcast_from_memory(self, timestamp: int, memory_summary: Dict[str, Any]) -> Dict[str, Any]:
        """Convenience helper to build+broadcast a summary from memory stats."""
        summary = self.create_summary(
            timestamp=timestamp,
            anomaly_rate=float(memory_summary.get("recent_anomaly_rate", 0.0)),
            normal_count=int(memory_summary.get("normal_count", 0)),
            anomaly_count=int(memory_summary.get("anomaly_count", 0)),
            tool_preferences=memory_summary.get("tool_usage_distribution", memory_summary.get("tool_usage", {})),
            mean_confidence=float(memory_summary.get("mean_confidence", 0.5)),
            num_experiences=int(memory_summary.get("total_experiences", 0)),
        )
        return self.broadcast_summary(summary)

    def receive_summary(self, summary: Union[AgentSummary, Dict[str, Any]]) -> bool:
        """Receive and store peer summary. Returns True if accepted."""
        if not self.enabled:
            return False

        parsed = self._coerce_summary(summary)
        if parsed is None:
            return False

        # Ignore self loopback
        if parsed.agent_id == self.agent_id:
            return False

        if parsed.agent_id not in self.received_messages:
            self.received_messages[parsed.agent_id] = []

        peer_history = self.received_messages[parsed.agent_id]
        peer_history.append(parsed)
        if len(peer_history) > self.max_history_per_peer:
            self.received_messages[parsed.agent_id] = peer_history[-self.max_history_per_peer :]

        self.communication_cost_bytes_received += self._estimate_payload_size(parsed.to_dict())
        return True

    def receive_summaries(self, summaries: List[Union[AgentSummary, Dict[str, Any]]]) -> int:
        """Receive a batch of summaries and return count accepted."""
        accepted = 0
        for summary in summaries:
            if self.receive_summary(summary):
                accepted += 1
        return accepted

    def get_peer_summaries(self, agent_id: int) -> List[AgentSummary]:
        """Get summaries for one peer."""
        return self.received_messages.get(int(agent_id), [])

    def get_network_context(self, window: int = 20) -> Dict[str, Any]:
        """
        Aggregate recent peer summaries into guidance features.

        Returns:
            {
                "has_peer_context": bool,
                "peer_count": int,
                "network_anomaly_rate": float,
                "network_confidence": float,
                "recommended_tools": Dict[int, float],
                "communication_cost": Dict[str, int],
            }
        """
        if not self.received_messages:
            return {
                "has_peer_context": False,
                "peer_count": 0,
                "network_anomaly_rate": 0.0,
                "network_confidence": 0.5,
                "recommended_tools": {i: 1.0 / NUM_TOOLS for i in range(NUM_TOOLS)},
                "communication_cost": self.get_communication_cost(),
            }

        all_anomaly_rates: List[float] = []
        all_confidences: List[float] = []
        all_tool_prefs: Dict[int, List[float]] = {i: [] for i in range(NUM_TOOLS)}

        for peer_history in self.received_messages.values():
            recent = peer_history[-window:] if window > 0 else peer_history
            for summary in recent:
                all_anomaly_rates.append(float(summary.anomaly_rate))
                all_confidences.append(float(summary.mean_confidence))
                for tool_id, pref in summary.tool_preferences.items():
                    if int(tool_id) in all_tool_prefs:
                        all_tool_prefs[int(tool_id)].append(float(pref))

        recommended_tools = self._get_recommended_tools(all_tool_prefs)

        return {
            "has_peer_context": True,
            "peer_count": len(self.received_messages),
            "network_anomaly_rate": float(np.mean(all_anomaly_rates)) if all_anomaly_rates else 0.0,
            "network_confidence": float(np.mean(all_confidences)) if all_confidences else 0.5,
            "recommended_tools": recommended_tools,
            "communication_cost": self.get_communication_cost(),
        }

    def get_aggregate_insights(self) -> Dict[str, Any]:
        """Backward-compatible alias for aggregated network context."""
        context = self.get_network_context()
        if not context["has_peer_context"]:
            return {"message": "No communications received"}
        return {
            "network_anomaly_rate": context["network_anomaly_rate"],
            "network_confidence": context["network_confidence"],
            "peer_count": context["peer_count"],
            "recommended_tools": context["recommended_tools"],
        }

    def should_update_strategy(self, current_tool_pref: Dict[int, float]) -> bool:
        """Decide if peer recommendations differ enough to adapt local strategy."""
        insights = self.get_aggregate_insights()
        peer_recs = insights.get("recommended_tools")
        if not peer_recs:
            return False

        diff = 0.0
        normalized_current = self._normalize_tool_preferences(current_tool_pref)
        for tool_id in range(NUM_TOOLS):
            diff += abs(normalized_current.get(tool_id, 1.0 / NUM_TOOLS) - peer_recs.get(tool_id, 1.0 / NUM_TOOLS))

        return diff > 0.1

    def get_communication_history(self) -> List[Dict[str, Any]]:
        """Get local broadcast history as dictionaries."""
        return [msg.to_dict() for msg in self.message_history]

    def get_communication_cost(self) -> Dict[str, int]:
        """Get communication overhead statistics in bytes."""
        return {
            "bytes_sent": int(self.communication_cost_bytes_sent),
            "bytes_received": int(self.communication_cost_bytes_received),
            "bytes_total": int(self.communication_cost_bytes_sent + self.communication_cost_bytes_received),
        }

    def clear_history(self) -> None:
        """Clear message history and communication counters."""
        self.message_history.clear()
        self.received_messages.clear()
        self.communication_cost_bytes_sent = 0
        self.communication_cost_bytes_received = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get communicator statistics."""
        num_sent = len(self.message_history)
        num_received = sum(len(msgs) for msgs in self.received_messages.values())

        return {
            "messages_sent": num_sent,
            "messages_received": num_received,
            "peers_communicated_with": len(self.received_messages),
            "enabled": self.enabled,
            "communication_cost": self.get_communication_cost(),
        }

    def _normalize_tool_preferences(self, tool_preferences: Dict[int, float]) -> Dict[int, float]:
        """Normalize tool preference map to a valid probability distribution."""
        normalized: Dict[int, float] = {i: 0.0 for i in range(NUM_TOOLS)}
        for tool_id, score in tool_preferences.items():
            try:
                idx = int(tool_id)
            except (TypeError, ValueError):
                continue
            if idx in normalized:
                normalized[idx] = max(0.0, float(score))

        total = float(sum(normalized.values()))
        if total <= 0.0:
            return {i: 1.0 / NUM_TOOLS for i in range(NUM_TOOLS)}

        return {i: normalized[i] / total for i in range(NUM_TOOLS)}

    def _coerce_summary(self, summary: Union[AgentSummary, Dict[str, Any]]) -> Optional[AgentSummary]:
        """Parse incoming summary payload safely."""
        if isinstance(summary, AgentSummary):
            return summary

        if isinstance(summary, dict):
            try:
                return AgentSummary.from_dict(summary)
            except (TypeError, ValueError, KeyError):
                return None

        return None

    def _get_recommended_tools(self, tool_prefs: Dict[int, List[float]]) -> Dict[int, float]:
        """Aggregate peer tool preferences into recommendation distribution."""
        means = {}
        for tool_id in range(NUM_TOOLS):
            values = tool_prefs.get(tool_id, [])
            means[tool_id] = float(np.mean(values)) if values else 0.0
        return self._normalize_tool_preferences(means)

    def _estimate_payload_size(self, payload: Dict[str, Any]) -> int:
        """Estimate payload size in bytes for communication-overhead accounting."""
        try:
            return len(json.dumps(payload, separators=(",", ":")))
        except (TypeError, ValueError):
            return 0

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"Communicator(agent_id={self.agent_id}, "
            f"enabled={self.enabled}, "
            f"sent={len(self.message_history)})"
        )
