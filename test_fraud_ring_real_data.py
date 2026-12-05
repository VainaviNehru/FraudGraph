import pandas as pd
from fraud_ring_detector import analyze_fraud_rings

print("Loading FraudGraph sample data...")

df = pd.read_csv("data/fraudgraph_sample.csv")

# Use a small subset for initial testing
df = df.head(500)

print("Transactions loaded:", len(df))

# Run fraud ring analysis
results = analyze_fraud_rings(df)

print("\n========== REAL DATA RING ANALYSIS ==========")

print("Nodes:", results["graph"].number_of_nodes())
print("Edges:", results["graph"].number_of_edges())
print("Fan-in patterns:", len(results["fan_in"]))
print("Fan-out patterns:", len(results["fan_out"]))
print("Cycles:", len(results["cycles"]))
print("Total rings:", results["total_rings_detected"])

print("\n========== TOP RISK PATTERNS ==========")

for ring in sorted(
    results["rings"],
    key=lambda x: x["risk_score"],
    reverse=True
)[:10]:
    print(ring)