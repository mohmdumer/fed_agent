"""
Data Preprocessing Package

Modules:
- load_nbaiot: Load N-BaIoT dataset
- preprocess_nbaiot: Normalize and clean data
- generate_tool_labels: Convert labels to tool selection targets
- split_clients: Distribute data to FL clients
"""

from .load_nbaiot import (
    load_nbaiot_dataset,
    save_dataset,
    get_dataset_info,
)

from .preprocess_nbaiot import (
    NBaIoTPreprocessor,
    preprocess_nbaiot_data,
    get_data_stats,
)

from .generate_tool_labels import (
    ToolLabelGenerator,
    generate_tool_labels_for_data,
    save_tool_labels,
    load_tool_labels,
)

from .split_clients import (
    ClientDataDistributor,
    create_client_splits,
)

__all__ = [
    # Loading
    "load_nbaiot_dataset",
    "save_dataset",
    "get_dataset_info",
    # Preprocessing
    "NBaIoTPreprocessor",
    "preprocess_nbaiot_data",
    "get_data_stats",
    # Tool labels
    "ToolLabelGenerator",
    "generate_tool_labels_for_data",
    "save_tool_labels",
    "load_tool_labels",
    # Client splits
    "ClientDataDistributor",
    "create_client_splits",
]
