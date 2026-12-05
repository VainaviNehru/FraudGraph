import pandas as pd

from fraud_ring_detector import (
    build_transaction_graph,
    detect_fan_in,
    detect_fan_out,
    detect_cycles,
    score_fraud_rings
)


# Create artificial transactions for testing
data = {
    "nameOrig": [
        "A1", "A2", "A3",       # Fan-in
        "B1", "B1", "B1",       # Fan-out
        "C1", "C2", "C3"        # Cycle
    ],

    "nameDest": [
        "TARGET", "TARGET", "TARGET",
        "B2", "B3", "B4",
        "C2", "C3", "C1"
    ],

    "amount": [
        1000, 2000, 3000,
        500, 600, 700,
        100, 200, 300
    ]
}

df = pd.DataFrame(data)


# Build graph
graph = build_transaction_graph(df)


# Run detection algorithms
fan_in = detect_fan_in(graph)
fan_out = detect_fan_out(graph)
cycles = detect_cycles(graph)


print("\n========== FAN-IN DETECTION ==========")
print(fan_in)

print("\n========== FAN-OUT DETECTION ==========")
print(fan_out)

print("\n========== CYCLE DETECTION ==========")
print(cycles)


print("\n========== TEST SUMMARY ==========")

print("Fan-in detected:", len(fan_in) > 0)
print("Fan-out detected:", len(fan_out) > 0)
print("Cycle detected:", len(cycles) > 0)

if fan_in and fan_out and cycles:
    print("\nALL TESTS PASSED!")
else:
    print("\nSOME TESTS FAILED!")

    from fraud_ring_detector import score_fraud_rings

ring_results = score_fraud_rings(fan_in, fan_out, cycles)

print("\n========== FRAUD RING RISK SCORES ==========")

for ring in ring_results:
    print(ring)

    from fraud_ring_detector import analyze_fraud_rings

unified_results = analyze_fraud_rings(df)

print("\n========== UNIFIED FRAUD RING ANALYSIS ==========")
print("Total rings detected:", unified_results["total_rings_detected"])

for ring in unified_results["rings"]:
    print(ring)

    print("\n========== AUTOMATED SCORE VALIDATION ==========")

assert len(unified_results["rings"]) == 3, "Incorrect number of patterns"

fan_in_result = next(
    ring for ring in unified_results["rings"]
    if ring["pattern"] == "FAN_IN"
)

fan_out_result = next(
    ring for ring in unified_results["rings"]
    if ring["pattern"] == "FAN_OUT"
)

cycle_result = next(
    ring for ring in unified_results["rings"]
    if ring["pattern"] == "CYCLE"
)

assert fan_in_result["risk_score"] == 55
assert fan_out_result["risk_score"] == 55
assert cycle_result["risk_score"] == 90

assert fan_in_result["risk_level"] == "MEDIUM"
assert fan_out_result["risk_level"] == "MEDIUM"
assert cycle_result["risk_level"] == "CRITICAL"

print("Fan-in score validation: PASSED")
print("Fan-out score validation: PASSED")
print("Cycle score validation: PASSED")
print("Pattern count validation: PASSED")

print("\nALL AUTOMATED VALIDATIONS PASSED!")

