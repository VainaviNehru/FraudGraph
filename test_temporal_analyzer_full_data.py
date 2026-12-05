
import pandas as pd
from temporal_graph_analyzer import detect_transaction_chains

print("Loading full PaySim dataset...")

df = pd.read_csv(
    "data/raw/PS_20174392719_1491204439457_log.csv",
    usecols=["nameOrig", "nameDest", "step"]
)

print("Transactions loaded:", len(df))

print("\nRunning main temporal chain detector...")

chains = detect_transaction_chains(
    df,
    maximum_gap=3
)

print("\n========== MAIN ANALYZER FULL DATA TEST ==========")

print("Detected chains:", len(chains))

if chains:

    chain_df = pd.DataFrame(chains)

    print("\n========== GAP DISTRIBUTION ==========")
    print(chain_df["time_gap"].value_counts().sort_index())

    print("\n========== SAMPLE CHAINS ==========")
    print(chain_df.head(10).to_string(index=False))

    print("\nMain detector validation: PASSED")

else:
    print("No chains detected.")
    print("Main detector validation: FAILED")

print("\n========== TEST COMPLETED ==========")
