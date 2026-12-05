
import pandas as pd
from bisect import bisect_right

print("Loading full PaySim dataset...")

df = pd.read_csv(
    "data/raw/PS_20174392719_1491204439457_log.csv",
    usecols=["nameOrig", "nameDest", "step", "amount"]
)

df["step"] = pd.to_numeric(df["step"], errors="coerce")
df.dropna(subset=["nameOrig", "nameDest", "step"], inplace=True)
df.sort_values("step", inplace=True)

print("Transactions loaded:", len(df))

# Build outgoing transaction index
outgoing = {}

for row in df.itertuples(index=False):
    outgoing.setdefault(row.nameOrig, []).append(
        (row.step, row.nameDest)
    )

# Sort each account's outgoing transactions by step
for account in outgoing:
    outgoing[account].sort(key=lambda x: x[0])

print("\n========== FULL DATA CHAIN DIAGNOSTICS ==========")

chains = []
maximum_gap = 3
maximum_chains = 10000

for row in df.itertuples(index=False):

    source = row.nameOrig
    intermediary = row.nameDest
    first_step = row.step

    if intermediary not in outgoing:
        continue

    transactions = outgoing[intermediary]
    steps = [item[0] for item in transactions]

    start_index = bisect_right(steps, first_step)
    end_index = bisect_right(steps, first_step + maximum_gap)

    for second_step, second_target in transactions[start_index:end_index]:

        chains.append({
            "source": source,
            "intermediary": intermediary,
            "destination": second_target,
            "first_step": first_step,
            "second_step": second_step,
            "time_gap": second_step - first_step
        })

        if len(chains) >= maximum_chains:
            break

    if len(chains) >= maximum_chains:
        break

print("Detected chains:", len(chains))

if chains:

    chain_df = pd.DataFrame(chains)

    print("\n========== GAP DISTRIBUTION ==========")
    print(chain_df["time_gap"].value_counts().sort_index())

    print("\n========== SAMPLE CHAINS ==========")
    print(chain_df.head(20).to_string(index=False))

else:
    print("No chains found within the configured time window.")

print("\n========== DIAGNOSTICS COMPLETED ==========")
