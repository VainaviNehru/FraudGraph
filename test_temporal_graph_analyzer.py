
import pandas as pd

from temporal_graph_analyzer import (
    analyze_transaction_timing,
    detect_rapid_transfers,
    detect_transaction_chains,
    analyze_temporal_patterns
)

# Controlled test dataset
data = [
    ["A1", "A2", 100, 1],
    ["A2", "A3", 90, 2],

    ["B1", "B2", 200, 4],
    ["B2", "B3", 180, 7],

    ["C1", "C2", 300, 10],
    ["C2", "C3", 250, 11],
    ["C3", "C1", 200, 12],

    ["D1", "D2", 500, 20]
]

df = pd.DataFrame(
    data,
    columns=["nameOrig", "nameDest", "amount", "step"]
)

print("\n========== TEMPORAL GRAPH TEST ==========")

graph = analyze_transaction_timing(df)

print("Graph nodes:", graph.number_of_nodes())
print("Graph edges:", graph.number_of_edges())

assert graph.number_of_nodes() == 11
assert graph.number_of_edges() == 8

print("Graph validation: PASSED")


print("\n========== RAPID TRANSFER TEST ==========")

rapid = detect_rapid_transfers(df, time_window=3)

print("Detected rapid transfers:", len(rapid))

for item in rapid:
    print(item)

assert len(rapid) == 4

print("Rapid transfer validation: PASSED")


print("\n========== TRANSACTION CHAIN TEST ==========")

chains = detect_transaction_chains(df, maximum_gap=3)

print("Detected chains:", len(chains))

for chain in chains:
    print(chain)

assert len(chains) == 4

print("Transaction chain validation: PASSED")


print("\n========== COMPLETE PIPELINE TEST ==========")

results = analyze_temporal_patterns(
    df,
    time_window=3,
    maximum_gap=3
)

print("Total rapid transfers:", results["total_rapid_transfers"])
print("Total transaction chains:", results["total_chains"])

assert results["total_rapid_transfers"] == 4
assert results["total_chains"] == 4

print("\n==========================================")
print("ALL TEMPORAL ANALYSIS TESTS PASSED!")
print("==========================================")
