import pandas as pd

df = pd.read_csv("data/fraudgraph_sample.csv")

df["step"] = pd.to_numeric(df["step"], errors="coerce")

receivers = set(df["nameDest"])
senders = set(df["nameOrig"])

intermediary_accounts = receivers.intersection(senders)

print("\n========== TEMPORAL DIAGNOSTICS ==========")

print("Total transactions:", len(df))
print("Unique senders:", len(senders))
print("Unique receivers:", len(receivers))
print("Accounts that both receive and send:", len(intermediary_accounts))

print("\n========== INTERMEDIARY ACCOUNT ANALYSIS ==========")

if intermediary_accounts:

    intermediary_df = df[
        df["nameOrig"].isin(intermediary_accounts)
    ]

    print("Transactions sent by intermediary accounts:",
          len(intermediary_df))

    print("Intermediary account sample:",
          list(intermediary_accounts)[:10])

else:
    print("No accounts overlap between sender and receiver sets.")

print("\n========== STEP RANGE ==========")

print("Minimum step:", df["step"].min())
print("Maximum step:", df["step"].max())
print("Unique steps:", df["step"].nunique())

print("\n========== DIAGNOSTICS COMPLETED ==========")