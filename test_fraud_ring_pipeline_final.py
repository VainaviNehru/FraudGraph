import pandas as pd

from fraud_ring_detector import analyze_fraud_rings

# Construct a dataset containing multiple suspicious structures
df = pd.DataFrame({
    "nameOrig": [
        # Fan-in
        "A1", "A2", "A3",

        # Fan-out
        "B1", "B1", "B1",

        # Cycle
        "C1", "C2", "C3",

        # Repeated transaction
        "D1", "D1"
    ],
    "nameDest": [
        "TARGET", "TARGET", "TARGET",

        "B2", "B3", "B4",

        "C2", "C3", "C1",

        "D2", "D2"
    ],
    "amount": [
        100, 200, 300,
        400, 500, 600,
        700, 800, 900,
        1000, 2000
    ],
    "step": [
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        10, 11
    ]
})

print("\n========== FINAL PIPELINE VALIDATION ==========")

results = analyze_fraud_rings(df)

print("Nodes:", results["graph"].number_of_nodes())
print("Edges:", results["graph"].number_of_edges())
print("Fan-in:", len(results["fan_in"]))
print("Fan-out:", len(results["fan_out"]))
print("Cycles:", len(results["cycles"]))
print("Total scored patterns:", results["total_rings_detected"])

# Validate graph
assert results["graph"].number_of_nodes() == 13
assert results["graph"].number_of_edges() == 10

# Validate fan-in
assert any(
    pattern["target_account"] == "TARGET"
    for pattern in results["fan_in"]
)

# Validate fan-out
assert any(
    pattern["source_account"] == "B1"
    for pattern in results["fan_out"]
)

# Validate cycle
assert any(
    set(pattern["accounts"]) == {"C1", "C2", "C3"}
    for pattern in results["cycles"]
)

# Validate repeated transactions
assert results["graph"]["D1"]["D2"]["transaction_count"] == 2
assert results["graph"]["D1"]["D2"]["total_amount"] == 3000

# Validate unified scores
assert results["total_rings_detected"] >= 3

print("\nGraph validation: PASSED")
print("Fan-in validation: PASSED")
print("Fan-out validation: PASSED")
print("Cycle validation: PASSED")
print("Aggregation validation: PASSED")
print("Unified scoring validation: PASSED")

print("\nALL FINAL PIPELINE VALIDATIONS PASSED!")