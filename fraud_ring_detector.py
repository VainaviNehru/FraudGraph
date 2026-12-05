import pandas as pd
import networkx as nx


# ============================================================
# 1. BUILD TRANSACTION GRAPH
# ============================================================

def build_transaction_graph(df):
    """
    Build a directed transaction graph.

    Each node represents an account.
    Each directed edge represents transactions from one account to another.

    Multiple transactions between the same accounts are aggregated.
    """

    required_columns = ["nameOrig", "nameDest", "amount"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    working_df = df.copy()

    working_df["nameOrig"] = working_df["nameOrig"].astype(str)
    working_df["nameDest"] = working_df["nameDest"].astype(str)
    working_df["amount"] = pd.to_numeric(
        working_df["amount"], errors="coerce"
    )

    working_df = working_df.dropna(
        subset=["nameOrig", "nameDest", "amount"]
    )

    # Aggregate transactions between account pairs
    aggregation = {
        "amount": ["sum", "count", "mean", "min", "max"]
    }

    if "step" in working_df.columns:
        aggregation["step"] = ["min", "max"]

    grouped = working_df.groupby(
        ["nameOrig", "nameDest"],
        sort=False
    ).agg(aggregation)

    graph = nx.DiGraph()

    # Add aggregated edges
    for (sender, receiver), row in grouped.iterrows():

        total_amount = float(row[("amount", "sum")])
        transaction_count = int(row[("amount", "count")])
        average_amount = float(row[("amount", "mean")])
        minimum_amount = float(row[("amount", "min")])
        maximum_amount = float(row[("amount", "max")])

        edge_data = {
            "total_amount": total_amount,
            "transaction_count": transaction_count,
            "average_amount": average_amount,
            "minimum_amount": minimum_amount,
            "maximum_amount": maximum_amount
        }

        if "step" in working_df.columns:
            edge_data["first_step"] = int(row[("step", "min")])
            edge_data["last_step"] = int(row[("step", "max")])

        graph.add_edge(
            sender,
            receiver,
            **edge_data
        )

    return graph


# ============================================================
# 2. FAN-IN DETECTION
# ============================================================

def detect_fan_in(graph, minimum_accounts=3):
    """
    Detect accounts receiving money from multiple accounts.
    """

    suspicious_patterns = []

    for node in graph.nodes():

        incoming_accounts = list(graph.predecessors(node))

        if len(incoming_accounts) >= minimum_accounts:

            total_transactions = sum(
                graph[source][node]["transaction_count"]
                for source in incoming_accounts
            )

            total_amount = sum(
                graph[source][node]["total_amount"]
                for source in incoming_accounts
            )

            suspicious_patterns.append({
                "pattern": "FAN_IN",
                "target_account": node,
                "source_accounts": incoming_accounts,
                "account_count": len(incoming_accounts),
                "transaction_count": total_transactions,
                "total_amount": total_amount
            })

    return suspicious_patterns


# ============================================================
# 3. FAN-OUT DETECTION
# ============================================================

def detect_fan_out(graph, minimum_accounts=3):
    """
    Detect accounts sending money to multiple accounts.
    """

    suspicious_patterns = []

    for node in graph.nodes():

        outgoing_accounts = list(graph.successors(node))

        if len(outgoing_accounts) >= minimum_accounts:

            total_transactions = sum(
                graph[node][target]["transaction_count"]
                for target in outgoing_accounts
            )

            total_amount = sum(
                graph[node][target]["total_amount"]
                for target in outgoing_accounts
            )

            suspicious_patterns.append({
                "pattern": "FAN_OUT",
                "source_account": node,
                "target_accounts": outgoing_accounts,
                "account_count": len(outgoing_accounts),
                "transaction_count": total_transactions,
                "total_amount": total_amount
            })

    return suspicious_patterns


# ============================================================
# 4. CYCLE DETECTION
# ============================================================

def detect_cycles(
    graph,
    minimum_cycle_length=3,
    maximum_cycle_length=5,
    maximum_search_nodes=1500,
    maximum_cycles=1000
):
    """
    Detect short circular transaction patterns.

    Safety controls:
    - Searches only a bounded graph when the graph is large.
    - Limits cycle length.
    - Limits the total number of returned cycles.
    """

    suspicious_patterns = []

    if graph.number_of_nodes() == 0:
        return suspicious_patterns

    search_graph = graph

    # Restrict cycle search to the highest-degree nodes
    # when the graph becomes too large.
    if graph.number_of_nodes() > maximum_search_nodes:

        ranked_nodes = sorted(
            graph.nodes(),
            key=lambda node: graph.degree(node),
            reverse=True
        )

        selected_nodes = ranked_nodes[:maximum_search_nodes]

        search_graph = graph.subgraph(selected_nodes).copy()

    # Bounded cycle enumeration
    try:
        cycles = nx.simple_cycles(
            search_graph,
            length_bound=maximum_cycle_length
        )

    except TypeError:
        raise RuntimeError(
            "Your NetworkX version does not support bounded cycle detection. "
            "Upgrade NetworkX using: pip install --upgrade networkx"
        )

    for cycle in cycles:

        cycle_length = len(cycle)

        if minimum_cycle_length <= cycle_length <= maximum_cycle_length:

            cycle_amount = 0
            cycle_transactions = 0

            # Sum transaction information along the cycle
            for i in range(cycle_length):

                source = cycle[i]
                target = cycle[(i + 1) % cycle_length]

                edge_data = search_graph[source][target]

                cycle_amount += edge_data["total_amount"]
                cycle_transactions += edge_data["transaction_count"]

            suspicious_patterns.append({
                "pattern": "CYCLE",
                "accounts": cycle,
                "cycle_length": cycle_length,
                "total_amount": cycle_amount,
                "transaction_count": cycle_transactions
            })

        # Stop if the cycle limit has been reached
        if len(suspicious_patterns) >= maximum_cycles:
            break

    return suspicious_patterns


# ============================================================
# 5. RISK SCORING
# ============================================================

def score_fraud_rings(fan_in, fan_out, cycles):
    """
    Assign heuristic prioritization scores to detected patterns.

    These scores are NOT fraud probabilities.
    """

    ring_results = []

    # --------------------------------------------------------
    # FAN-IN SCORING
    # --------------------------------------------------------

    for pattern in fan_in:

        score = min(
            40 + pattern["account_count"] * 5,
            85
        )

        ring_results.append({
            "pattern": "FAN_IN",
            "accounts": (
                [pattern["target_account"]]
                + pattern["source_accounts"]
            ),
            "risk_score": score,
            "risk_level": (
                "CRITICAL" if score >= 80 else
                "HIGH" if score >= 60 else
                "MEDIUM"
            ),
            "account_count": pattern["account_count"],
            "transaction_count": pattern["transaction_count"],
            "total_amount": pattern["total_amount"]
        })

    # --------------------------------------------------------
    # FAN-OUT SCORING
    # --------------------------------------------------------

    for pattern in fan_out:

        score = min(
            40 + pattern["account_count"] * 5,
            85
        )

        ring_results.append({
            "pattern": "FAN_OUT",
            "accounts": (
                [pattern["source_account"]]
                + pattern["target_accounts"]
            ),
            "risk_score": score,
            "risk_level": (
                "CRITICAL" if score >= 80 else
                "HIGH" if score >= 60 else
                "MEDIUM"
            ),
            "account_count": pattern["account_count"],
            "transaction_count": pattern["transaction_count"],
            "total_amount": pattern["total_amount"]
        })

    # --------------------------------------------------------
    # CYCLE SCORING
    # --------------------------------------------------------

    for pattern in cycles:

        score = min(
            60 + pattern["cycle_length"] * 10,
            100
        )

        ring_results.append({
            "pattern": "CYCLE",
            "accounts": pattern["accounts"],
            "risk_score": score,
            "risk_level": (
                "CRITICAL" if score >= 80 else
                "HIGH" if score >= 60 else
                "MEDIUM"
            ),
            "account_count": pattern["cycle_length"],
            "transaction_count": pattern["transaction_count"],
            "total_amount": pattern["total_amount"]
        })

    # Highest-risk patterns first
    ring_results.sort(
        key=lambda result: result["risk_score"],
        reverse=True
    )

    return ring_results


# ============================================================
# 6. UNIFIED FRAUD RING ANALYSIS
# ============================================================

def analyze_fraud_rings(df):
    """
    Run the complete fraud ring detection pipeline.
    """

    graph = build_transaction_graph(df)

    fan_in = detect_fan_in(graph)

    fan_out = detect_fan_out(graph)

    cycles = detect_cycles(graph)

    ring_results = score_fraud_rings(
        fan_in,
        fan_out,
        cycles
    )

    return {
        "graph": graph,
        "fan_in": fan_in,
        "fan_out": fan_out,
        "cycles": cycles,
        "rings": ring_results,
        "total_rings_detected": len(ring_results)
    }