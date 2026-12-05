import pandas as pd

from fraud_ring_detector import (
    build_transaction_graph,
    detect_cycles
)

# Construct known transaction cycles
df = pd.DataFrame({
    "nameOrig": [
        "A1", "A2", "A3",       # 3-node cycle
        "B1", "B2", "B3", "B4",  # 4-node cycle
        "C1", "C2"               # 2-node cycle (should be ignored)
    ],
    "nameDest": [
        "A2", "A3", "A1",
        "B2", "B3", "B4", "B1",
        "C2", "C1"
    ],
    "amount": [
        100, 200, 300,
        400, 500, 600, 700,
        800, 900
    ],
    "step": [
        1, 2, 3,
        4, 5, 6, 7,
        8, 9
    ]
})

graph = build_transaction_graph(df)

cycles = detect_cycles(
    graph,
    minimum_cycle_length=3,
    maximum_cycle_length=5
)

print("\n========== UPDATED CYCLE TEST ==========")

print("Nodes:", graph.number_of_nodes())
print("Edges:", graph.number_of_edges())
print("Cycles detected:", len(cycles))

for cycle in cycles:
    print(cycle)

# Validate known cycles
detected_lengths = sorted(
    cycle["cycle_length"]
    for cycle in cycles
)

assert 3 in detected_lengths
assert 4 in detected_lengths
assert 2 not in detected_lengths

print("\n3-node cycle: PASSED")
print("4-node cycle: PASSED")
print("2-node cycle exclusion: PASSED")

print("\nALL CYCLE VALIDATIONS PASSED!")