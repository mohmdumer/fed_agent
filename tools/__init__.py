"""
Tools Package

Specialized tools for analyzing network traffic.

Tools:
- StatsAnalyzerTool: Statistical analysis
- AnomalyDetectorTool: Anomaly detection using IsolationForest
- ClassifierTool: Multi-class attack classification using RandomForest
- APITool: Simulated external API/database lookup

All tools inherit from BaseTool interface.
"""

from .base_tool import BaseTool
from .stats_tool import StatsAnalyzerTool
from .anomaly_tool import AnomalyDetectorTool
from .classifier_tool import ClassifierTool
from .api_tool import APITool

__all__ = [
    "BaseTool",
    "StatsAnalyzerTool",
    "AnomalyDetectorTool",
    "ClassifierTool",
    "APITool",
]

# Tool registry for easy access
TOOL_REGISTRY = {
    0: StatsAnalyzerTool,
    1: AnomalyDetectorTool,
    2: ClassifierTool,
    3: APITool,
}

TOOL_NAMES = {
    0: "stats",
    1: "anomaly",
    2: "classifier",
    3: "api",
}


def create_tool(tool_id: int, **kwargs) -> BaseTool:
    """
    Factory function to create tools by ID.
    
    Args:
        tool_id: Tool ID (0-3)
        **kwargs: Additional tool parameters
    
    Returns:
        Tool instance
    
    Example:
        >>> anomaly_tool = create_tool(1, contamination=0.1)
        >>> classifier = create_tool(2, max_depth=8)
    """
    if tool_id not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool ID: {tool_id}")
    
    tool_class = TOOL_REGISTRY[tool_id]
    return tool_class(tool_id=tool_id, **kwargs)


def get_tool_name(tool_id: int) -> str:
    """Get human-readable tool name."""
    return TOOL_NAMES.get(tool_id, "unknown")
