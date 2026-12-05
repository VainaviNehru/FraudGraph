import pandas as pd

from fraud_ring_detector import (
    build_transaction_graph,
    detect_cycles
)

# Create a graph larger than the cycle-search threshold
transactions = []

# Create a known 3-account cycle
transactions.extend([
    {"nameOrig": "R1", "nameDest": "R2", "amount": 100, "step": 1},
    {"nameOrig": "R2", "nameDest": "R3", "amount": 200, "step": 2},
    {"nameOrig": "R3", "nameDest": "R1", "amount": 300, "step": 3},
])

# Create additional disconnected accounts
# This pushes the graph beyond 1500 nodes.
for i in range(750):
    transactions.append({
        "nameOrig": f"X{i}",
        "nameDest": f"Y{i}",
        "amount": 50,
        "step": i + 4
    })

df = pd.DataFrame(transactions)

graph = build_transaction_graph(df)

print("\n========== LARGE GRAPH SAFETY TEST ==========")

print("Nodes:", graph.number_of_nodes())
print("Edges:", graph.number_of_edges())

assert graph.number_of_nodes() > 1500

cycles = detect_cycles(
    graph,
    maximum_search_nodes=1500,
    maximum_cycle_length=5
)

print("Cycles detected:", len(cycles))

for cycle in cycles:
    print(cycle)

# Validate the known cycle is retained
assert any(
    cycle["cycle_length"] == 3
    and set(cycle["accounts"]) == {"R1", "R2", "R3"}
    for cycle in cycles
)

print("\nLarge graph threshold: PASSED")
print("Known cycle detection: PASSED")
print("\nALL SCALABILITY VALIDATIONS PASSED!")