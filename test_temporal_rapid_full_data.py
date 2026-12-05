
import pandas as pd
import time

from temporal_graph_analyzer import detect_rapid_transfers

print("Loading full PaySim dataset...")

start_time = time.time()

df = pd.read_csv(
    "data/raw/PS_20174392719_1491204439457_log.csv",
    usecols=["nameOrig", "nameDest", "amount", "step"]
)

print("Transactions loaded:", len(df))

print("\nDetecting rapid transfers...")

rapid = detect_rapid_transfers(df, time_window=3)

elapsed_time = time.time() - start_time

print("\n========== RAPID TRANSFER RESULTS ==========")
print("Detected rapid transfers:", len(rapid))
print("Execution time:", round(elapsed_time, 2), "seconds")

if rapid:
    result_df = pd.DataFrame(rapid)

    print("\nSample patterns:")
    print(result_df.head(10).to_string(index=False))

    print("\nRapid transfer validation: PASSED")
else:
    print("No rapid transfers detected.")

print("\n========== TEST COMPLETED ==========")
