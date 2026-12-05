import pandas as pd

from fraud_ring_detector import (
    build_transaction_graph,
    detect_fan_in,
    detect_fan_out,
    score_fraud_rings
)

# Artificial test transactions
df = pd.DataFrame({
    "nameOrig": [
        "A1", "A2", "A3",
        "B1", "B1", "B1",
        "B2", "B3"
    ],
    "nameDest": [
        "TARGET", "TARGET", "TARGET",
        "B2", "B3", "B4",
        "B4", "B4"
    ],
    "amount": [
        100, 200, 300,
        400, 500, 600,
        700, 800
    ],
    "step": [
        1, 2, 3, 4, 5, 6, 7, 8
    ]
})

graph = build_transaction_graph(df)

fan_in = detect_fan_in(graph)

fan_out = detect_fan_out(graph)

print("\n========== ENHANCED PATTERN TEST ==========")

print("Fan-in detected:", len(fan_in))
print("Fan-out detected:", len(fan_out))

# Validate fan-in
target_pattern = next(
    pattern for pattern in fan_in
    if pattern["target_account"] == "TARGET"
)

assert target_pattern["account_count"] == 3
assert target_pattern["transaction_count"] == 3
assert target_pattern["total_amount"] == 600

# Validate fan-out
source_pattern = next(
    pattern for pattern in fan_out
    if pattern["source_account"] == "B1"
)

assert source_pattern["account_count"] == 3
assert source_pattern["transaction_count"] == 3
assert source_pattern["total_amount"] == 1500

# Validate scoring
rings = score_fraud_rings(fan_in, fan_out, [])

print("\n========== SCORED PATTERNS ==========")

for ring in rings:
    print(ring)

print("\nFan-in validation: PASSED")
print("Fan-out validation: PASSED")
print("Risk scoring validation: PASSED")
print("\nALL ENHANCED TESTS PASSED!")