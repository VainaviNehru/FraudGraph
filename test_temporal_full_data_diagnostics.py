
import pandas as pd

print("Loading original PaySim transaction data...")

df = pd.read_csv(
    "data/raw/PS_20174392719_1491204439457_log.csv",
    usecols=["nameOrig", "nameDest", "step", "amount"]
)

df["step"] = pd.to_numeric(df["step"], errors="coerce")
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

df.dropna(subset=["nameOrig", "nameDest", "step", "amount"], inplace=True)

print("Transactions loaded:", len(df))

# ==================================================
# SENDER / RECEIVER OVERLAP ANALYSIS
# ==================================================

senders = set(df["nameOrig"])
receivers = set(df["nameDest"])
intermediary_accounts = senders.intersection(receivers)

print("\n========== FULL DATA TEMPORAL DIAGNOSTICS ==========")
print("Unique senders:", len(senders))
print("Unique receivers:", len(receivers))
print("Accounts that both receive and send:", len(intermediary_accounts))

# ==================================================
# INTERMEDIARY TRANSACTION ANALYSIS
# ==================================================

print("\n========== INTERMEDIARY ANALYSIS ==========")

if intermediary_accounts:

    intermediary_df = df[df["nameOrig"].isin(intermediary_accounts)]

    print("Transactions sent by intermediary accounts:",
          len(intermediary_df))

    print("Sample intermediary accounts:",
          list(intermediary_accounts)[:10])

else:
    print("No sender-receiver overlap found.")

# ==================================================
# TEMPORAL ANALYSIS
# ==================================================

print("\n========== STEP ANALYSIS ==========")

print("Minimum step:", df["step"].min())
print("Maximum step:", df["step"].max())
print("Unique steps:", df["step"].nunique())

# ==================================================
# TRANSACTION STEP DISTRIBUTION
# ==================================================

print("\n========== STEP DISTRIBUTION ==========")

step_counts = df["step"].value_counts().sort_index()

print("Transactions per step:")
print(step_counts)

# ==================================================
# FINAL
# ==================================================

print("\n========== FULL DATA DIAGNOSTICS COMPLETED ==========")
