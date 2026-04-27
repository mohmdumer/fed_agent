import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.iot_agent import IoTAgent
from config import config

def test_tool_selector():
    print("\n--- [Phase 3] Testing Tool Selector Model ---")
    agent = IoTAgent(agent_id=99)
    x = np.random.rand(1, config.num_features).astype(np.float32)
    
    # Check model output
    import torch
    x_tensor = torch.from_numpy(x)
    logits, probabilities = agent.model.forward_with_probabilities(x_tensor)
    
    print(f"Input shape: {x_tensor.shape}")
    print(f"Probabilities: {probabilities.detach().numpy()}")
    
    if probabilities.shape == (1, agent.num_tools):
        print("[PASS] Tensor size matches number of tools")
    else:
        print("[FAIL] Output shape mismatch")

def setup_mock_agent(agent_id=99):
    agent = IoTAgent(agent_id=agent_id)
    # Initialize and train tools
    for i in range(agent.num_tools):
        agent.executor.create_tool(i)
    
    mock_x = np.random.rand(10, config.num_features).astype(np.float32)
    mock_y = np.random.randint(0, 4, size=(10,))
    mock_y[0] = 0 # Ensure at least one normal sample for StatsAnalyzer
    agent.executor.train_all_tools(mock_x, mock_y)
    return agent

def test_planner_and_memory():
    print("\n--- [Phase 3] Testing Planner and Memory ---")
    agent = setup_mock_agent(agent_id=99)
    x1 = np.random.rand(1, config.num_features).astype(np.float32)
    x2 = np.random.rand(1, config.num_features).astype(np.float32)
    
    print("Agent processing sample 1...")
    result1 = agent.process(x1)
    print(f"Execution Order: {result1['execution_order']}")
    print(f"Final Decision: {result1['final_decision']['prediction']}")
    print(f"Memory Size: {len(agent.memory)}")
    
    print("\nAgent processing sample 2...")
    result2 = agent.process(x2)
    print(f"Execution Order: {result2['execution_order']}")
    print(f"Final Decision: {result2['final_decision']['prediction']}")
    print(f"Memory Size: {len(agent.memory)}")
    
    if len(agent.memory) > 0:
        print("[PASS] Memory grows and stores experiences")
    else:
        print("[FAIL] Memory did not update correctly")
        
    if len(result1['execution_order']) >= 1:
        print("[PASS] Planner initiates execution order correctly")
    else:
        print("[FAIL] Planner returned empty execution order")

def test_communication():
    print("\n--- [Phase 3] Testing Communication Module ---")
    agent1 = setup_mock_agent(agent_id=1)
    agent2 = setup_mock_agent(agent_id=2)
    
    # Process some dummy data to put stuff in memory
    x = np.random.rand(1, config.num_features).astype(np.float32)
    agent1.process(x)
    
    # Send summary
    summary = agent1.communicate(timestamp=1)
    print(f"Agent 1 Summary: {summary.__dict__}")
    
    # Receive summary
    agent2.receive_communication(summary)
    peer_context = agent2.communicator.get_network_context()
    print(f"Agent 2 Peer Context: {peer_context}")
    
    if peer_context.get('has_peer_context', False):
        print("[PASS] Communication successful and peer context updated")
    else:
        print("[FAIL] Communication module failed to share context")

if __name__ == "__main__":
    print("Starting Agentic System Tests...")
    test_tool_selector()
    test_planner_and_memory()
    test_communication()
