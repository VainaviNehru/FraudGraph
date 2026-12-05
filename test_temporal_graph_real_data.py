import pandas as pd
from temporal_graph_analyzer import analyze_temporal_patterns

print("Loading FraudGraph sample data...")

df = pd.read_csv("data/fraudgraph_sample.csv")

print("Transactions loaded:", len(df))

print("\nRunning temporal analysis...")
results = analyze_temporal_patterns(df)

print("\n========== REAL DATA TEMPORAL ANALYSIS ==========")

print("Nodes:", results["graph"].number_of_nodes())
print("Edges:", results["graph"].number_of_edges())

print("Rapid transfers:", results["total_rapid_transfers"])
print("Transaction chains:", results["total_chains"])

print("\n========== TOP RAPID TRANSFERS ==========")

for item in results["rapid_transfers"][:10]:
    print(item)

print("\n========== TOP TRANSACTION CHAINS ==========")

for chain in results["transaction_chains"][:10]:
    print(chain)

print("\nREAL DATA TEMPORAL ANALYSIS COMPLETED!")