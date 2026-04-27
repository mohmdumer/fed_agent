# Federated Multi-Agent Tool-Using IoT System Architecture

This document provides a comprehensive architectural overview of the implemented system. It bridges the gap between raw data on IoT devices and a collaborative, privacy-preserving multi-agent learning framework.

---

## 1. High-Level System Topology

At the macro level, the system uses a **Federated Learning (FL)** topology. Instead of sending sensitive IoT sensor data to a central cloud server, each IoT device possesses its own autonomous "Agent." The agents train locally and only share their learned "knowledge" (model weights) with the central server.

```mermaid
graph TD
    subgraph Central Server ["Central Federated Server (Flower)"]
        Aggregator["Aggregator (FedAvg Strategy)"]
        GlobalModel["Global Tool-Selector Model"]
    end

    subgraph IoT_Device_1 ["IoT Edge Device 1 (Agent)"]
        Data1[("Local Data \n(Non-IID)")]
        Brain1["Agent Brain \n(ToolSelectorMLP)"]
        Tools1[["Local Tools \n(Stats, RF, IF, API)"]]
        
        Data1 -.-> Brain1
        Brain1 <--> Tools1
    end

    subgraph IoT_Device_2 ["IoT Edge Device 2 (Agent)"]
        Data2[("Local Data \n(Non-IID)")]
        Brain2["Agent Brain \n(ToolSelectorMLP)"]
        Tools2[["Local Tools \n(Stats, RF, IF, API)"]]
        
        Data2 -.-> Brain2
        Brain2 <--> Tools2
    end
    
    subgraph IoT_Device_N ["IoT Edge Device N (Agent)"]
        DataN[("Local Data \n(Non-IID)")]
        BrainN["Agent Brain \n(ToolSelectorMLP)"]
        ToolsN[["Local Tools \n(Stats, RF, IF, API)"]]
        
        DataN -.-> BrainN
        BrainN <--> ToolsN
    end

    Brain1 <==> |"1. Send Local Weights \n 2. Receive Global Weights"| Aggregator
    Brain2 <==> |"1. Send Local Weights \n 2. Receive Global Weights"| Aggregator
    BrainN <==> |"1. Send Local Weights \n 2. Receive Global Weights"| Aggregator
    GlobalModel --- Aggregator
```

---

## 2. The Internal Agentic Loop (Micro-Architecture)

Zooming in on a single **IoT Edge Device**, we see the true "Agentic" nature of the system. The agent does not simply classify data; it uses an internal loop to perceive the data, plan a strategy, execute external tools, and update its memory.

```mermaid
sequenceDiagram
    participant Sensor as IoT Sensor Data
    participant Model as ToolSelectorMLP (Brain)
    participant Planner as Agent Planner
    participant Executor as Tool Executor
    participant Tools as Tool Registry
    participant Memory as Agent Memory

    Sensor->>Model: 1. Perceive (Input Features)
    Model->>Planner: 2. Predict Tool Probabilities
    
    activate Planner
    Planner->>Planner: 3. Formulate Plan (Escalation Logic)
    Planner->>Executor: 4. Request Tool Execution
    deactivate Planner
    
    activate Executor
    Executor->>Tools: 5. Invoke Selected Tool (e.g., Stats/RF)
    Tools-->>Executor: 6. Return Predictions & Confidence
    deactivate Executor
    
    Executor-->>Model: 7. Return Final Result
    Executor->>Memory: 8. Log Experience (Scratchpad)
    
    note over Model, Memory: During Local Training Phase
    Memory->>Model: 9. Replay Experiences for Local Training Update
```

---

## 3. Core Component Deep Dive

The system is compartmentalized into five distinct functional domains:

### A. Preprocessing & Data Pipeline (`preprocessing/`)
*   **Role:** Prepares the N-BaIoT (or similar) dataset.
*   **Mechanism:** Normalizes features and maps abstract labels to tangible "Tool Labels" (e.g., teaching the system that a specific DDoS attack is best handled by the Random Forest Tool).
*   **Distribution:** Employs a Dirichlet distribution script (`split_clients.py`) to simulate real-world **Non-IID** (Non-Independent and Identically Distributed) data, meaning Device 1 might see mostly normal traffic, while Device 2 sees mostly Mirai attacks.

### B. The Tool Box (`tools/`)
These are the "actuators" of the agent. They share a unified `BaseTool` interface, allowing new tools to be added seamlessly.
*   **Tool 0 (StatsAnalyzer):** Deterministic, statistical checks. Fast but rigid.
*   **Tool 1 (AnomalyDetector):** IsolationForest. Good for zero-day/unknown distributions.
*   **Tool 2 (Classifier):** RandomForest. Highly accurate for known multi-class attacks.
*   **Tool 3 (API Tool):** Simulates checking an external threat database.

### C. The Agent Logic (`agents/`)
*   **ToolSelectorMLP:** A PyTorch Neural Network. Given network traffic features, it outputs a probability distribution over the 4 tools.
*   **Planner (`planner.py`):** Acts as the agent's logic gate. If the chosen tool returns a low confidence score, the planner triggers an *escalation* to try a secondary tool (e.g., falling back to the API tool).
*   **Memory (`memory.py`):** A bounded circular buffer (O(1) space) that records the state, the chosen tool, and the outcome, creating a historical context used during the training phase.

### D. Federated Orchestration (`fl/`)
*   **Client (`client.py`):** Wraps the local `IoTAgent` inside a Flower `NumPyClient`. It intercepts requests from the server to start local training and extracts the PyTorch weights.
*   **Server (`server.py`):** Coordinates the training rounds.
*   **Strategy (`strategy.py`):** Utilizes `FedAvg` (Federated Averaging). It takes the updated brains (weights) from all active agents, weighs them by the amount of data each agent saw, averages them into a newly refined Global Brain, and broadcasts it back.

---

## 4. End-to-End Implementation Workflow

When you run `main.py`, the system executes chronologically through these implementation phases:

1.  **Environment Initialization:** Loads settings from `.env` (CPU/GPU, number of clients, FL rounds).
2.  **Data Ingestion:** Raw CSVs are read, sanitized, scaled, and split among the virtual clients.
3.  **Tool Bootstrapping:** The base tools (RF, IF) are trained offline on a subset of data and saved to the `checkpoints/` directory. 
4.  **Agent Instantiation:** *N* instances of `IoTAgent` are spawned. Each is injected with a copy of the pre-trained tools and a fresh PyTorch brain.
5.  **Baseline Training:** Agents do an initial pass of local training to establish baseline metrics.
6.  **Federated Learning Simulation:** The Flower engine starts.
    *   *Round 1 to N:* Server sends global weights -> Agents train locally on their distinct data -> Agents return updated weights -> Server averages them.
7.  **Final Evaluation:** Post-FL, the agents are re-evaluated against a test set. Their precision, recall, F1 scores, and tool-selection entropy are logged to demonstrate the quantitative improvement generated by the federated multi-agent approach.
