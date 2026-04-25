"""
Executor Module

Purpose:
--------
Manage tool execution and invocation. Handles:
- Tool registry and instantiation
- Single/batch tool execution
- Error handling
- Tool training

Features:
---------
- Tool factory and registry
- Batch execution
- Tool lifecycle management
- Statistics tracking
"""

from typing import Dict, Any, List, Optional, Union, Tuple
import numpy as np
from pathlib import Path
from config import config
from tools import (
    BaseTool,
    StatsAnalyzerTool,
    AnomalyDetectorTool,
    ClassifierTool,
    APITool,
    create_tool,
    get_tool_name,
)


class ToolExecutor:
    """
    Manages tool instantiation and execution.
    
    Responsibilities:
    - Maintain registry of tools
    - Execute tools on demand
    - Track execution statistics
    - Handle tool errors
    """
    
    def __init__(self, num_tools: int = 4):
        """
        Initialize executor.
        
        Args:
            num_tools: Number of tools (default 4)
        """
        self.num_tools = num_tools
        self.tools: Dict[int, BaseTool] = {}
        self.execution_stats = {i: {'count': 0, 'errors': 0} for i in range(num_tools)}
    
    def create_tool(self, tool_id: int, **kwargs) -> BaseTool:
        """
        Create and register a tool.
        
        Args:
            tool_id: Tool ID
            **kwargs: Tool-specific parameters
        
        Returns:
            Tool instance
        
        Example:
            >>> executor = ToolExecutor()
            >>> anomaly = executor.create_tool(1, contamination=0.1)
        """
        if tool_id in self.tools:
            raise ValueError(f"Tool {tool_id} already registered")
        
        tool = create_tool(tool_id, **kwargs)
        self.tools[tool_id] = tool
        
        return tool
    
    def get_tool(self, tool_id: int) -> BaseTool:
        """
        Get tool instance.
        
        Args:
            tool_id: Tool ID
        
        Returns:
            Tool instance
        
        Raises:
            KeyError if tool not registered
        """
        if tool_id not in self.tools:
            raise KeyError(f"Tool {tool_id} not found. Available: {list(self.tools.keys())}")
        return self.tools[tool_id]
    
    def register_tool(self, tool_id: int, tool: BaseTool) -> None:
        """
        Register an existing tool.
        
        Args:
            tool_id: Tool ID
            tool: Tool instance
        """
        self.tools[tool_id] = tool
    
    def execute(
        self,
        tool_id: int,
        X: np.ndarray,
        return_confidence: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Execute a tool on input.
        
        Args:
            tool_id: Which tool to execute
            X: Input features
            return_confidence: Whether to return confidence scores
        
        Returns:
            Predictions, optionally with confidence scores
        
        Raises:
            KeyError if tool not found
        """
        try:
            tool = self.get_tool(tool_id)
            
            if not tool.is_trained:
                raise RuntimeError(f"Tool {tool_id} ({get_tool_name(tool_id)}) not trained")
            
            if return_confidence:
                result = tool.predict_with_confidence(X)
            else:
                result = tool.predict(X)
            
            self.execution_stats[tool_id]['count'] += 1
            return result
        
        except Exception as e:
            self.execution_stats[tool_id]['errors'] += 1
            raise
    
    def execute_batch(
        self,
        tool_ids: List[int],
        X: np.ndarray,
    ) -> Dict[int, np.ndarray]:
        """
        Execute multiple tools on same input (ensemble).
        
        Args:
            tool_ids: List of tool IDs
            X: Input features
        
        Returns:
            Dictionary of tool_id -> predictions
        
        Example:
            >>> executor.execute_batch([0, 1, 2], X)
            >>> {0: array([...]), 1: array([...]), 2: array([...])}
        """
        results = {}
        for tool_id in tool_ids:
            try:
                results[tool_id] = self.execute(tool_id, X, return_confidence=False)
            except Exception as e:
                print(f"Error executing tool {tool_id}: {e}")
                results[tool_id] = None
        
        return results
    
    def train_tool(
        self,
        tool_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train a tool.
        
        Args:
            tool_id: Which tool to train
            X_train: Training features
            y_train: Training labels
            **kwargs: Additional training parameters
        
        Returns:
            Training results
        """
        tool = self.get_tool(tool_id)
        return tool.train(X_train, y_train, **kwargs)
    
    def evaluate_tool(
        self,
        tool_id: int,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate a tool.
        
        Args:
            tool_id: Which tool to evaluate
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Evaluation metrics
        """
        tool = self.get_tool(tool_id)
        return tool.evaluate(X_test, y_test)
    
    def train_all_tools(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ) -> Dict[int, Dict[str, Any]]:
        """
        Train all registered tools.
        
        Args:
            X_train: Training features
            y_train: Training labels
            **kwargs: Additional parameters
        
        Returns:
            Dictionary of tool_id -> results
        """
        results = {}
        for tool_id in self.tools:
            print(f"\nTraining tool {tool_id} ({get_tool_name(tool_id)})...")
            results[tool_id] = self.train_tool(tool_id, X_train, y_train, **kwargs)
        
        return results
    
    def evaluate_all_tools(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[int, Dict[str, float]]:
        """
        Evaluate all tools.
        
        Args:
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Dictionary of tool_id -> metrics
        """
        results = {}
        for tool_id in self.tools:
            results[tool_id] = self.evaluate_tool(tool_id, X_test, y_test)
        
        return results
    
    def save_tool(self, tool_id: int, path: str) -> None:
        """Save a tool."""
        tool = self.get_tool(tool_id)
        tool.save(path)
    
    def load_tool(self, tool_id: int, path: str) -> None:
        """Load a tool."""
        tool = self.get_tool(tool_id)
        tool.load(path)
    
    def save_all_tools(self, directory: str = None) -> None:
        """
        Save all tools.
        
        Args:
            directory: Where to save (default: checkpoints/models)
        """
        if directory is None:
            directory = config.models_dir
        
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        for tool_id, tool in self.tools.items():
            tool_name = get_tool_name(tool_id)
            path = directory / f"{tool_name}_tool.pkl"
            tool.save(str(path))
    
    def load_all_tools(self, directory: str = None) -> None:
        """
        Load all tools.
        
        Args:
            directory: Where to load from (default: checkpoints/models)
        """
        if directory is None:
            directory = config.models_dir
        
        directory = Path(directory)
        
        for tool_id, tool in self.tools.items():
            tool_name = get_tool_name(tool_id)
            path = directory / f"{tool_name}_tool.pkl"
            if path.exists():
                tool.load(str(path))
    
    def get_execution_stats(self) -> Dict[int, Dict[str, int]]:
        """Get execution statistics."""
        return self.execution_stats.copy()
    
    def get_tool_status(self) -> Dict[int, Dict[str, Any]]:
        """Get status of all tools."""
        status = {}
        for tool_id, tool in self.tools.items():
            status[tool_id] = {
                'name': get_tool_name(tool_id),
                'is_trained': tool.is_trained,
                'executions': self.execution_stats[tool_id]['count'],
                'errors': self.execution_stats[tool_id]['errors'],
            }
        return status
    
    def print_status(self) -> None:
        """Print tool status."""
        print("\nTool Executor Status:")
        print("-" * 60)
        for tool_id in sorted(self.tools.keys()):
            tool = self.tools[tool_id]
            status = "trained" if tool.is_trained else "untrained"
            execs = self.execution_stats[tool_id]['count']
            errors = self.execution_stats[tool_id]['errors']
            print(f"  Tool {tool_id} ({get_tool_name(tool_id):12s}): "
                  f"{status:10s} | Executions: {execs:4d} | Errors: {errors}")
        print("-" * 60)
