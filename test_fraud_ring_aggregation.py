import pandas as pd
from fraud_ring_detector import build_transaction_graph

# Create test transactions
df = pd.DataFrame({
    "nameOrig": ["A1", "A1", "A1", "B1"],
    "nameDest": ["B1", "B1", "B1", "C1"],
    "amount": [100, 200, 300, 500],
    "step": [1, 2, 3, 4]
})

graph = build_transaction_graph(df)

print("\n========== AGGREGATION TEST ==========")

print("Nodes:", graph.number_of_nodes())
print("Edges:", graph.number_of_edges())

edge = graph["A1"]["B1"]

print("\nA1 -> B1")
print("Transaction count:", edge["transaction_count"])
print("Total amount:", edge["total_amount"])
print("Average amount:", edge["average_amount"])
print("Minimum amount:", edge["minimum_amount"])
print("Maximum amount:", edge["maximum_amount"])
print("First step:", edge["first_step"])
print("Last step:", edge["last_step"])

# Automated validation
assert graph.number_of_nodes() == 3
assert graph.number_of_edges() == 2
assert edge["transaction_count"] == 3
assert edge["total_amount"] == 600
assert edge["average_amount"] == 200
assert edge["minimum_amount"] == 100
assert edge["maximum_amount"] == 300
assert edge["first_step"] == 1
assert edge["last_step"] == 3

print("\nAGGREGATION TEST PASSED!")