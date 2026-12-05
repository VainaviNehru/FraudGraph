
import pandas as pd
import networkx as nx
from bisect import bisect_right


def analyze_transaction_timing(df):
    required_columns = ["nameOrig", "nameDest", "step", "amount"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    data = df[required_columns].copy()

    data["step"] = pd.to_numeric(data["step"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    data = data.dropna(subset=required_columns)

    graph = nx.DiGraph()

    grouped = data.groupby(
        ["nameOrig", "nameDest"]
    ).agg(
        transaction_count=("amount", "count"),
        total_amount=("amount", "sum"),
        first_step=("step", "min"),
        last_step=("step", "max")
    ).reset_index()

    for row in grouped.itertuples(index=False):
        graph.add_edge(
            row.nameOrig,
            row.nameDest,
            transaction_count=row.transaction_count,
            total_amount=row.total_amount,
            first_step=row.first_step,
            last_step=row.last_step
        )

    return graph


def detect_rapid_transfers(df, time_window=3):
    required_columns = ["nameOrig", "nameDest", "step", "amount"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    data = df[required_columns].copy()

    data["nameOrig"] = data["nameOrig"].astype(str)
    data["nameDest"] = data["nameDest"].astype(str)
    data["step"] = pd.to_numeric(data["step"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")

    data = data.dropna(subset=required_columns)

    incoming = data[
        ["nameDest", "step", "amount"]
    ].rename(columns={
        "nameDest": "account",
        "step": "incoming_step",
        "amount": "incoming_amount"
    })

    outgoing = data[
        ["nameOrig", "step", "amount"]
    ].rename(columns={
        "nameOrig": "account",
        "step": "outgoing_step",
        "amount": "outgoing_amount"
    })

    intermediaries = (
        set(incoming["account"]) &
        set(outgoing["account"])
    )

    incoming = incoming[
        incoming["account"].isin(intermediaries)
    ]

    outgoing = outgoing[
        outgoing["account"].isin(intermediaries)
    ]

    matches = incoming.merge(outgoing, on="account")

    matches["time_gap"] = (
        matches["outgoing_step"] - matches["incoming_step"]
    )

    matches = matches[
        (matches["time_gap"] > 0) &
        (matches["time_gap"] <= time_window)
    ]

    rapid_transfers = []

    for row in matches.itertuples(index=False):
        rapid_transfers.append({
            "pattern": "RAPID_TRANSFER",
            "account": row.account,
            "incoming_step": row.incoming_step,
            "outgoing_step": row.outgoing_step,
            "time_gap": row.time_gap,
            "incoming_amount": row.incoming_amount,
            "outgoing_amount": row.outgoing_amount
        })

    return rapid_transfers


def detect_transaction_chains(df, maximum_gap=3, maximum_chains=10000):
    required_columns = ["nameOrig", "nameDest", "step"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    data = df[required_columns].copy()
    data["step"] = pd.to_numeric(data["step"], errors="coerce")
    data = data.dropna(subset=required_columns)

    data["nameOrig"] = data["nameOrig"].astype(str)
    data["nameDest"] = data["nameDest"].astype(str)

    receiver_accounts = set(data["nameDest"].unique())

    outgoing = data[
        data["nameOrig"].isin(receiver_accounts)
    ]

    outgoing_index = {}

    for row in outgoing.itertuples(index=False):
        outgoing_index.setdefault(row.nameOrig, []).append(
            (row.step, row.nameDest)
        )

    outgoing_steps = {}
    outgoing_targets = {}

    for account, transactions in outgoing_index.items():
        transactions.sort(key=lambda item: item[0])
        outgoing_steps[account] = [item[0] for item in transactions]
        outgoing_targets[account] = [item[1] for item in transactions]

    incoming = data[data["nameDest"].isin(outgoing_index)]

    chains = []

    for row in incoming.itertuples(index=False):
        intermediary = row.nameDest
        first_step = row.step

        steps = outgoing_steps[intermediary]
        targets = outgoing_targets[intermediary]

        start_index = bisect_right(steps, first_step)
        end_index = bisect_right(steps, first_step + maximum_gap)

        for index in range(start_index, end_index):
            chains.append({
                "pattern": "TRANSACTION_CHAIN",
                "source_account": row.nameOrig,
                "intermediary_account": intermediary,
                "destination_account": targets[index],
                "first_step": first_step,
                "second_step": steps[index],
                "time_gap": steps[index] - first_step
            })

            if len(chains) >= maximum_chains:
                return chains

    return chains


def analyze_temporal_patterns(df, time_window=3, maximum_gap=3):
    graph = analyze_transaction_timing(df)

    rapid_transfers = detect_rapid_transfers(
        df,
        time_window=time_window
    )

    chains = detect_transaction_chains(
        df,
        maximum_gap=maximum_gap
    )

    return {
        "graph": graph,
        "rapid_transfers": rapid_transfers,
        "total_rapid_transfers": len(rapid_transfers),
        "chains": chains,
        "total_chains": len(chains)
    }
