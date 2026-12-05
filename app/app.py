import streamlit as st
import joblib
import json
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt
from pathlib import Path

from temporal_graph_analyzer import (
    detect_rapid_transfers,
    detect_transaction_chains
)

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FraudGraph AI",
    page_icon="🔎",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "fraudgraph_xgb_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
ENCODER_PATH = MODEL_DIR / "encoder.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# ============================================================
# LOAD MODEL ARTIFACTS
# ============================================================

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, scaler, encoder, metadata


try:
    model, scaler, encoder, metadata = load_artifacts()
    ARTIFACTS_LOADED = True
except Exception as e:
    ARTIFACTS_LOADED = False
    st.error(f"Could not load model artifacts: {e}")
    model = scaler = encoder = metadata = None


@st.cache_resource
def load_shap_explainer(_model):
    return shap.TreeExplainer(_model)


NUMERIC_FEATURES = [
    "step", "amount", "oldbalanceOrg", "oldbalanceDest"
]

MODEL_FEATURES = metadata["feature_names"] if ARTIFACTS_LOADED else []

THRESHOLD = (
    metadata.get("threshold", 0.982667)
    if ARTIFACTS_LOADED else 0.982667
)


# ============================================================
# RECEIVER HISTORY
# ============================================================

def add_receiver_history(data):
    data = data.copy()

    if "historical_receiver_tx_count" in data.columns:
        data["historical_receiver_tx_count"] = (
            data["historical_receiver_tx_count"].fillna(0)
        )
        return data

    if "nameDest" not in data.columns or "step" not in data.columns:
        data["historical_receiver_tx_count"] = 0
        return data

    data["_original_order"] = np.arange(len(data))

    receiver_step_counts = (
        data.groupby(["nameDest", "step"], sort=False)
        .size()
        .reset_index(name="receiver_step_count")
    )

    receiver_step_counts = receiver_step_counts.sort_values(
        ["nameDest", "step"]
    )

    receiver_step_counts["historical_receiver_tx_count"] = (
        receiver_step_counts.groupby("nameDest")["receiver_step_count"].cumsum()
        - receiver_step_counts["receiver_step_count"]
    )

    data = data.merge(
        receiver_step_counts[
            ["nameDest", "step", "historical_receiver_tx_count"]
        ],
        on=["nameDest", "step"],
        how="left"
    )

    data["historical_receiver_tx_count"] = (
        data["historical_receiver_tx_count"].fillna(0)
    )

    data = data.sort_values("_original_order").drop(
        columns=["_original_order"]
    )

    return data


# ============================================================
# PREPARE MODEL INPUT
# ============================================================

def prepare_model_input(data):
    data = data.copy()

    for feature in NUMERIC_FEATURES:
        if feature not in data.columns:
            raise ValueError(f"Missing required feature: {feature}")

    if "type" not in data.columns:
        raise ValueError("Missing required feature: type")

    if "historical_receiver_tx_count" not in data.columns:
        data["historical_receiver_tx_count"] = 0

    numeric_data = data[NUMERIC_FEATURES].astype(float)
    scaled_numeric = scaler.transform(numeric_data)

    encoded_type = encoder.transform(data[["type"]])

    if hasattr(encoded_type, "toarray"):
        encoded_type = encoded_type.toarray()

    combined = np.column_stack([
        scaled_numeric,
        encoded_type,
        data["historical_receiver_tx_count"].astype(float).values
    ])

    return pd.DataFrame(
        combined,
        columns=MODEL_FEATURES,
        index=data.index
    )


# ============================================================
# PREDICTION
# ============================================================

def predict_transactions(data):
    if not ARTIFACTS_LOADED:
        raise RuntimeError("Model artifacts are unavailable.")

    data = data.copy()
    X = prepare_model_input(data)

    probabilities = model.predict_proba(X)[:, 1]

    data["fraud_probability"] = probabilities
    data["predicted_fraud"] = (probabilities >= THRESHOLD).astype(int)
    data["risk_level"] = np.where(
        probabilities >= THRESHOLD, "HIGH RISK", "LOW RISK"
    )

    return data


# ============================================================
# INTERACTIVE GRAPH HELPER
# ============================================================

def render_interactive_network(graph_data, title="Transaction Network"):
    graph_data = graph_data.copy()

    if graph_data.empty:
        st.warning("No transactions available for visualization.")
        return

    G = nx.MultiDiGraph()

    for _, row in graph_data.iterrows():
        G.add_edge(
            str(row["nameOrig"]),
            str(row["nameDest"]),
            amount=float(row["amount"]),
            fraud=int(row["predicted_fraud"]),
            probability=float(row["fraud_probability"]),
            transaction_type=str(row["type"]),
            step=int(row["step"])
        )

    if G.number_of_nodes() == 0:
        st.warning("No accounts available.")
        return

    # Layout
    positions = nx.spring_layout(
        G,
        seed=42,
        k=0.8,
        iterations=60
    )

    # Account statistics
    node_stats = {}

    for node in G.nodes():
        sent = graph_data[
            graph_data["nameOrig"].astype(str) == node
        ]

        received = graph_data[
            graph_data["nameDest"].astype(str) == node
        ]

        incident = graph_data[
            (graph_data["nameOrig"].astype(str) == node)
            | (graph_data["nameDest"].astype(str) == node)
        ]

        node_stats[node] = {
            "sent_count": len(sent),
            "received_count": len(received),
            "total_involved": len(incident),
            "total_sent": float(sent["amount"].sum()),
            "total_received": float(received["amount"].sum()),
            "flagged_count": int(incident["predicted_fraud"].sum()),
            "mean_probability": float(
                incident["fraud_probability"].mean()
            ) if len(incident) else 0
        }

    flagged_nodes = {
        node
        for source, destination, edge in G.edges(data=True)
        if edge["fraud"] == 1
        for node in (source, destination)
    }

    # Edge rendering
    edge_traces = []

    for source, destination, edge in G.edges(data=True):
        x0, y0 = positions[source]
        x1, y1 = positions[destination]

        edge_color = "#FF4B4B" if edge["fraud"] == 1 else "#7A8793"

        edge_traces.append(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(
                    color=edge_color,
                    width=2.5 if edge["fraud"] == 1 else 1
                ),
                hovertemplate=(
                    f"From: {source}<br>"
                    f"To: {destination}<br>"
                    f"Amount: ₹{edge['amount']:,.2f}<br>"
                    f"Type: {edge['transaction_type']}<br>"
                    f"Fraud probability: {edge['probability']:.2%}<br>"
                    f"Flagged: {'Yes' if edge['fraud'] else 'No'}"
                    "<extra></extra>"
                ),
                showlegend=False
            )
        )

    # Node rendering
    node_x, node_y, node_text, node_hover, node_colors, node_sizes = (
        [], [], [], [], [], []
    )

    for node in G.nodes():
        x, y = positions[node]
        stats = node_stats[node]

        node_x.append(x)
        node_y.append(y)
        node_text.append(node)

        node_hover.append(
            f"Account: {node}<br>"
            f"Transactions involved: {stats['total_involved']}<br>"
            f"Sent: {stats['sent_count']}<br>"
            f"Received: {stats['received_count']}<br>"
            f"Flagged transactions: {stats['flagged_count']}<br>"
            f"Total sent: ₹{stats['total_sent']:,.2f}<br>"
            f"Total received: ₹{stats['total_received']:,.2f}<br>"
            f"Average probability: {stats['mean_probability']:.2%}"
        )

        node_colors.append(
            "#FF4B4B" if node in flagged_nodes else "#5DADE2"
        )

        node_sizes.append(
            min(16 + stats["total_involved"] * 3, 45)
        )

    fig = go.Figure()

    for trace in edge_traces:
        fig.add_trace(trace)

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            hovertext=node_hover,
            hoverinfo="text",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=1.5, color="white"),
                opacity=0.9
            ),
            name="Accounts"
        )
    )

    fig.update_layout(
        title=title,
        height=700,
        template="plotly_dark",
        showlegend=False,
        hovermode="closest",
        dragmode="pan",
        margin=dict(l=10, r=10, t=60, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor="#111827"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displayModeBar": True,
            "modeBarButtonsToAdd": ["select2d", "lasso2d"]
        }
    )

    st.caption(
        "Red accounts are connected to model-flagged transactions. "
        "Red edges indicate flagged transactions. These are model "
        "signals, not proof of criminal activity."
    )

    # Account selector
    account_options = sorted(G.nodes())

    selected_account = st.selectbox(
        "Select an account to investigate",
        options=account_options,
        key=f"account_selector_{title}"
    )

    selected_stats = node_stats[selected_account]

    st.subheader("Selected Account Details")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Transactions", selected_stats["total_involved"])
    c2.metric("Flagged Transactions", selected_stats["flagged_count"])
    c3.metric("Total Sent", f"₹{selected_stats['total_sent']:,.2f}")
    c4.metric("Total Received", f"₹{selected_stats['total_received']:,.2f}")

    account_transactions = graph_data[
        (graph_data["nameOrig"].astype(str) == selected_account)
        | (graph_data["nameDest"].astype(str) == selected_account)
    ]

    st.subheader("Transactions involving selected account")

    st.dataframe(
        account_transactions,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Selected Account Transactions",
        data=account_transactions.to_csv(index=False).encode("utf-8"),
        file_name="fraudgraph_selected_account_transactions.csv",
        mime="text/csv",
        key=f"account_download_{title}"
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🔎 FraudGraph AI")
st.sidebar.caption("Graph-Based Financial Fraud Detection")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Transaction Analysis",
        "Batch Analysis",
        "Network Investigation",
        "Model Explainability",
        "Fraud Analytics",
        "Graph Intelligence",
        "Temporal Analysis",
        "Case Report Generator"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("""
**Model:** XGBoost

**Graph Feature:** Historical Receiver Transaction Count

**Dataset:** PaySim
""")


# ============================================================
# PAGE 1 — DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("🔎 FraudGraph AI")
    st.subheader("Financial Fraud Detection Dashboard")

    st.markdown("""
    FraudGraph combines machine learning predictions with transaction
    network analysis to identify suspicious financial activity.
    """)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Dataset Transactions", "6.36 Million")
    col2.metric("Dataset Fraud Cases", "8,213")
    col3.metric("Dataset Fraud Rate", "0.1291%")
    col4.metric("Detection Model", "XGBoost")

    st.divider()
    st.subheader("Fraud Detection Pipeline")

    st.markdown("""
    1. **Transaction Data** – Financial transaction records.
    2. **Feature Engineering** – Extract transaction characteristics.
    3. **Receiver History** – Calculate receiver transaction history.
    4. **XGBoost Prediction** – Predict transaction fraud risk.
    5. **Network Investigation** – Explore sender-receiver relationships.
    6. **Account Investigation** – Rank accounts for further review.
    7. **Explainability** – Understand model feature contributions.
    """)

    st.divider()
    st.subheader("Model Configuration")

    col1, col2 = st.columns(2)

    col1.metric("Decision Threshold", f"{THRESHOLD:.6f}")
    col2.metric(
        "Model Type",
        metadata.get("model_type", "XGBoost")
        if ARTIFACTS_LOADED else "Unavailable"
    )

    if ARTIFACTS_LOADED:
        st.write("Features used by the model:")
        st.code("\n".join(MODEL_FEATURES))


# ============================================================
# PAGE 2 — TRANSACTION ANALYSIS
# ============================================================

elif page == "Transaction Analysis":

    st.title("🔬 Transaction Analysis")

    st.markdown(
        "Enter transaction details to obtain a FraudGraph prediction."
    )

    with st.form("transaction_form"):

        step = st.number_input("Transaction Step", min_value=0, value=400)

        transaction_type = st.selectbox(
            "Transaction Type",
            ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
        )

        amount = st.number_input("Transaction Amount", min_value=0.0, value=100000.0)
        oldbalanceOrg = st.number_input("Sender Old Balance", min_value=0.0, value=150000.0)
        oldbalanceDest = st.number_input("Receiver Old Balance", min_value=0.0, value=10000.0)

        historical_receiver_tx_count = st.number_input(
            "Historical Receiver Transaction Count",
            min_value=0,
            value=0
        )

        submit = st.form_submit_button("Analyze Transaction")

    if submit:

        input_data = pd.DataFrame([{
            "step": step,
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "oldbalanceDest": oldbalanceDest,
            "historical_receiver_tx_count": historical_receiver_tx_count
        }])

        try:
            result = predict_transactions(input_data)
            probability = float(result["fraud_probability"].iloc[0])
            prediction = int(result["predicted_fraud"].iloc[0])

            st.divider()

            col1, col2 = st.columns(2)

            col1.metric("Fraud Probability", f"{probability:.2%}")
            col2.metric("Model Decision", "SUSPICIOUS" if prediction else "LOW RISK")

            st.progress(probability)

            if prediction:
                st.error("⚠️ This transaction was flagged by FraudGraph.")
            else:
                st.success("✅ This transaction was not flagged by the model.")

            st.caption(
                "A low-risk decision does not guarantee that a transaction "
                "is legitimate."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ============================================================
# PAGE 3 — BATCH ANALYSIS
# ============================================================

elif page == "Batch Analysis":

    st.title("📊 Batch Transaction Analysis")

    st.info(
        "Required columns: step, type, amount, oldbalanceOrg, "
        "oldbalanceDest, historical_receiver_tx_count"
    )

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        key="batch_upload"
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)
        st.dataframe(data.head(), use_container_width=True)

        required_columns = [
            "step", "type", "amount", "oldbalanceOrg",
            "oldbalanceDest", "historical_receiver_tx_count"
        ]

        missing_columns = [
            c for c in required_columns if c not in data.columns
        ]

        if missing_columns:
            st.error("Missing required columns: " + ", ".join(missing_columns))

        else:

            if st.button("Run Batch Prediction", key="batch_run"):
                try:
                    st.session_state["batch_result"] = predict_transactions(data)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

            if "batch_result" in st.session_state:

                result = st.session_state["batch_result"]
                flagged = result[result["predicted_fraud"] == 1]

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Transactions", f"{len(result):,}")
                col2.metric("Flagged", f"{len(flagged):,}")
                col3.metric("Total Amount", f"₹{result['amount'].sum():,.2f}")
                col4.metric("Flagged Amount", f"₹{flagged['amount'].sum():,.2f}")

                st.subheader("Prediction Results")
                st.dataframe(result, use_container_width=True)

                summary = pd.DataFrame({
                    "Category": ["Not Flagged", "Flagged"],
                    "Transactions": [
                        len(result) - len(flagged),
                        len(flagged)
                    ]
                })

                st.bar_chart(summary.set_index("Category"))

                st.download_button(
                    "Download Prediction Results",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="fraudgraph_batch_results.csv",
                    mime="text/csv"
                )


# ============================================================
# PAGE 4 — NETWORK INVESTIGATION
# ============================================================

elif page == "Network Investigation":

    st.title("🕸️ Network Investigation")

    st.markdown("""
    Investigate transaction relationships between sender and receiver accounts.
    FraudGraph generates model predictions and interactive account networks.
    """)

    st.info(
        "Required CSV columns: nameOrig, nameDest, step, type, amount, "
        "oldbalanceOrg, oldbalanceDest"
    )

    uploaded_file = st.file_uploader(
        "Upload network transaction CSV",
        type=["csv"],
        key="network_upload"
    )

    if uploaded_file is not None:

        raw_data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Transaction Preview")
        st.dataframe(raw_data.head(), use_container_width=True)

        required_columns = [
            "nameOrig", "nameDest", "step", "type",
            "amount", "oldbalanceOrg", "oldbalanceDest"
        ]

        missing_columns = [
            c for c in required_columns if c not in raw_data.columns
        ]

        if missing_columns:
            st.error("Missing required columns: " + ", ".join(missing_columns))

        else:

            if st.button(
                "Generate Predictions and Investigate Network",
                key="network_run"
            ):
                try:
                    prepared_data = add_receiver_history(raw_data)
                    result = predict_transactions(prepared_data)

                    # Replace previous network investigation results.
                    st.session_state["network_result"] = result

                except Exception as e:
                    st.error(f"Network prediction failed: {e}")

            if "network_result" in st.session_state:

                result = st.session_state["network_result"]

                st.divider()
                st.subheader("Prediction Results")

                flagged = result[result["predicted_fraud"] == 1]

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Transactions", f"{len(result):,}")
                col2.metric("Flagged Transactions", f"{len(flagged):,}")
                col3.metric("Total Amount", f"₹{result['amount'].sum():,.2f}")
                col4.metric("Flagged Amount", f"₹{flagged['amount'].sum():,.2f}")

                st.divider()

                # ------------------------------------------------
                # GRAPH FILTERS
                # ------------------------------------------------

                st.subheader("Interactive Transaction Network")

                graph_filter = st.selectbox(
                    "Network filter",
                    [
                        "All Transactions",
                        "Flagged Transactions Only",
                        "High Probability Transactions"
                    ],
                    key="network_graph_filter"
                )

                probability_filter = st.slider(
                    "Probability threshold for high-probability filter",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(THRESHOLD),
                    step=0.01,
                    key="network_probability_filter"
                )

                max_edges = st.slider(
                    "Maximum transactions to visualize",
                    min_value=10,
                    max_value=1000,
                    value=100,
                    step=10,
                    key="network_max_edges"
                )

                if graph_filter == "Flagged Transactions Only":
                    display_data = flagged.copy()

                elif graph_filter == "High Probability Transactions":
                    display_data = result[
                        result["fraud_probability"] >= probability_filter
                    ].copy()

                else:
                    display_data = result.copy()

                # Prioritize flagged transactions before graph limiting.
                display_data = display_data.sort_values(
                    ["predicted_fraud", "fraud_probability"],
                    ascending=False
                )

                graph_data = display_data.head(max_edges).copy()

                # ------------------------------------------------
                # GRAPH METRICS
                # ------------------------------------------------

                network_graph = nx.Graph()

                network_graph.add_edges_from(
                    graph_data[["nameOrig", "nameDest"]]
                    .astype(str)
                    .itertuples(index=False, name=None)
                )

                graph_metrics = st.columns(4)

                graph_metrics[0].metric(
                    "Accounts in Graph",
                    f"{network_graph.number_of_nodes():,}"
                )

                graph_metrics[1].metric(
                    "Transactions in Graph",
                    f"{len(graph_data):,}"
                )

                graph_metrics[2].metric(
                    "Flagged in Graph",
                    f"{int(graph_data['predicted_fraud'].sum()):,}"
                )

                graph_metrics[3].metric(
                    "Connected Components",
                    f"{nx.number_connected_components(network_graph):,}"
                    if network_graph.number_of_nodes() else "0"
                )

                # ------------------------------------------------
                # INTERACTIVE GRAPH
                # ------------------------------------------------

                render_interactive_network(
                    graph_data,
                    title="FraudGraph Interactive Transaction Network"
                )

                st.divider()

                st.subheader("Transactions in Current Filter")
                st.dataframe(display_data, use_container_width=True)

                st.subheader("Flagged Transaction Details")

                if len(flagged):
                    st.dataframe(flagged, use_container_width=True)
                else:
                    st.success("No transactions were flagged in this upload.")

                st.download_button(
                    "Download Model Prediction Results",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="fraudgraph_network_predictions.csv",
                    mime="text/csv"
                )
                # ============================================================
# ACCOUNT-LEVEL INVESTIGATION
# ============================================================

if page == "Network Investigation" and "network_result" in st.session_state:

    result = st.session_state["network_result"].copy()

    st.divider()
    st.title("🏦 Account-Level Investigation")

    account_records = []

    for _, row in result.iterrows():

        for account in [str(row["nameOrig"]), str(row["nameDest"])]:

            account_records.append({
                "account": account,
                "amount": float(row["amount"]),
                "flagged": int(row["predicted_fraud"]),
                "probability": float(row["fraud_probability"])
            })

    account_df = pd.DataFrame(account_records)

    account_summary = account_df.groupby("account").agg(
        transaction_count=("amount", "count"),
        total_amount_involved=("amount", "sum"),
        flagged_transactions=("flagged", "sum"),
        average_fraud_probability=("probability", "mean")
    ).reset_index()

    account_summary["average_fraud_probability"] *= 100

    sender_summary = result.groupby("nameOrig").agg(
        transactions_sent=("amount", "count"),
        total_sent=("amount", "sum")
    ).reset_index().rename(columns={"nameOrig": "account"})

    receiver_summary = result.groupby("nameDest").agg(
        transactions_received=("amount", "count"),
        total_received=("amount", "sum"),
        unique_senders=("nameOrig", "nunique")
    ).reset_index().rename(columns={"nameDest": "account"})

    account_summary = account_summary.merge(
        sender_summary, on="account", how="left"
    ).merge(
        receiver_summary, on="account", how="left"
    ).fillna(0)

    for column in [
        "transactions_sent", "transactions_received", "unique_senders"
    ]:
        account_summary[column] = account_summary[column].astype(int)

    # --------------------------------------------------------
    # PHASE 25 — HEURISTIC ACCOUNT RISK SCORE
    # --------------------------------------------------------

    account_summary["flagged_transaction_ratio"] = (
        account_summary["flagged_transactions"]
        / account_summary["transaction_count"].replace(0, 1)
    )

    account_summary["amount_percentile"] = (
        account_summary["total_amount_involved"].rank(pct=True) * 100
    )

    account_summary["sender_connectivity_percentile"] = (
        account_summary["unique_senders"].rank(pct=True) * 100
    )

    account_summary["risk_score"] = (
        0.35 * account_summary["average_fraud_probability"]
        + 0.30 * account_summary["flagged_transaction_ratio"] * 100
        + 0.20 * account_summary["amount_percentile"]
        + 0.15 * account_summary["sender_connectivity_percentile"]
    ).clip(0, 100).round(2)

    account_summary["account_risk_level"] = pd.cut(
        account_summary["risk_score"],
        bins=[-0.01, 24.99, 49.99, 74.99, 100],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    ).astype(str)

    account_summary = account_summary.sort_values(
        ["risk_score", "flagged_transactions", "total_amount_involved"],
        ascending=False
    )

    # --------------------------------------------------------
    # ACCOUNT METRICS
    # --------------------------------------------------------

    st.subheader("Account Investigation Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Unique Accounts", f"{len(account_summary):,}")

    col2.metric(
        "Accounts Involved in Flagged Transactions",
        f"{account_summary['flagged_transactions'].gt(0).sum():,}"
    )

    col3.metric(
        "Accounts with Multiple Senders",
        f"{account_summary['unique_senders'].gt(1).sum():,}"
    )

    st.divider()

    # --------------------------------------------------------
    # ACCOUNT RANKING
    # --------------------------------------------------------

    st.subheader("🏆 Account Risk Ranking")

    st.caption(
        "Risk score is a heuristic using average fraud probability (35%), "
        "flagged transaction ratio (30%), amount percentile (20%), and "
        "sender connectivity percentile (15%). It is not a calibrated "
        "account-level fraud probability."
    )

    st.dataframe(
        account_summary,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("📊 Account Risk Score Distribution")

    risk_counts = account_summary["account_risk_level"].value_counts().reindex(
        ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        fill_value=0
    )

    st.bar_chart(risk_counts)

    st.subheader("🚨 Highest-Risk Accounts")

    st.dataframe(
        account_summary[[
            "account",
            "risk_score",
            "account_risk_level",
            "flagged_transactions",
            "transaction_count",
            "average_fraud_probability",
            "total_amount_involved",
            "unique_senders"
        ]].head(20),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------------
    # RECEIVER ANALYSIS
    # --------------------------------------------------------

    st.subheader("🔄 Suspicious Receiver Analysis")

    suspicious_receivers = account_summary[
        account_summary["transactions_received"] > 0
    ].sort_values(
        ["flagged_transactions", "unique_senders", "total_received"],
        ascending=False
    )

    st.dataframe(
        suspicious_receivers[[
            "account",
            "transactions_received",
            "total_received",
            "unique_senders",
            "flagged_transactions",
            "average_fraud_probability"
        ]],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------------
    # MONEY FLOW
    # --------------------------------------------------------

    st.subheader("💸 Account Money Flow")

    money_flow = account_summary[[
        "account",
        "transactions_sent",
        "total_sent",
        "transactions_received",
        "total_received"
    ]].sort_values("total_sent", ascending=False)

    st.dataframe(
        money_flow,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # ACCOUNT REPORT
    # --------------------------------------------------------

    st.download_button(
        "Download Account Investigation Report",
        data=account_summary.to_csv(index=False).encode("utf-8"),
        file_name="fraudgraph_account_investigation.csv",
        mime="text/csv",
        key="download_account_report"
    )

    # ========================================================
    # FRAUD CLUSTER DETECTION
    # ========================================================

    st.divider()
    st.title("🕸️ Fraud Cluster Detection")

    st.markdown(
        "Identify connected account groups, circular money flows, and "
        "multiple-sender funnel patterns. These are investigative signals."
    )

    cluster_graph = nx.Graph()

    cluster_graph.add_edges_from(
        result[["nameOrig", "nameDest"]]
        .astype(str)
        .itertuples(index=False, name=None)
    )

    component_list = list(nx.connected_components(cluster_graph))

    component_lookup = {}

    for cluster_number, component_nodes in enumerate(component_list, start=1):
        for node in component_nodes:
            component_lookup[node] = cluster_number

    cluster_tx = result.copy()
    cluster_tx["nameOrig"] = cluster_tx["nameOrig"].astype(str)
    cluster_tx["nameDest"] = cluster_tx["nameDest"].astype(str)

    cluster_tx["cluster_id"] = cluster_tx["nameOrig"].map(component_lookup)

    cluster_summaries = []

    for cluster_number, component_nodes in enumerate(component_list, start=1):

        cluster_rows = cluster_tx[
            cluster_tx["cluster_id"] == cluster_number
        ]

        flagged_rows = cluster_rows[
            cluster_rows["predicted_fraud"] == 1
        ]

        directed_graph = nx.DiGraph()

        directed_graph.add_edges_from(
            cluster_rows[["nameOrig", "nameDest"]]
            .itertuples(index=False, name=None)
        )

        # Prevent unbounded cycle enumeration on large graphs.
        cycle_list = []

        if len(component_nodes) <= 100:
            try:
                cycle_list = list(
                    nx.simple_cycles(directed_graph)
                )[:1000]
            except Exception:
                cycle_list = []

        cycle_nodes = set()

        for cycle in cycle_list:
            cycle_nodes.update(cycle)

        receiver_counts = cluster_rows.groupby("nameDest")[
            "nameOrig"
        ].nunique()

        funnel_receivers = receiver_counts[
            receiver_counts >= 2
        ]

        cluster_summaries.append({
            "cluster_id": cluster_number,
            "accounts": len(component_nodes),
            "transactions": len(cluster_rows),
            "flagged_transactions": int(len(flagged_rows)),
            "flagged_amount": float(flagged_rows["amount"].sum()),
            "total_amount": float(cluster_rows["amount"].sum()),
            "average_fraud_probability": float(
                cluster_rows["fraud_probability"].mean() * 100
            ),
            "funnel_receivers": int(len(funnel_receivers)),
            "cycle_count": int(len(cycle_list)),
            "accounts_in_cycles": int(len(cycle_nodes))
        })

    cluster_summary_df = pd.DataFrame(cluster_summaries)

    if not cluster_summary_df.empty:

        cluster_summary_df = cluster_summary_df.sort_values(
            [
                "flagged_transactions",
                "cycle_count",
                "funnel_receivers",
                "average_fraud_probability",
                "total_amount"
            ],
            ascending=False
        )

        cluster_summary_df["cluster_id"] = (
            cluster_summary_df["cluster_id"].astype(int)
        )

        cluster_cols = st.columns(4)

        cluster_cols[0].metric(
            "Connected Clusters",
            f"{len(component_list):,}"
        )

        cluster_cols[1].metric(
            "Largest Cluster",
            f"{max(map(len, component_list), default=0):,} accounts"
        )

        cluster_cols[2].metric(
            "Clusters with Flagged Activity",
            f"{(cluster_summary_df['flagged_transactions'] > 0).sum():,}"
        )

        cluster_cols[3].metric(
            "Clusters with Cycles",
            f"{(cluster_summary_df['cycle_count'] > 0).sum():,}"
        )

        st.subheader("Cluster Risk Ranking")

        st.caption(
            "Ranking uses flagged activity, cycles, funnel patterns, "
            "average model score and amount. This is exploratory analysis."
        )

        st.dataframe(
            cluster_summary_df,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # SELECT CLUSTER
        # ----------------------------------------------------

        st.subheader("Investigate a Cluster")

        selected_cluster = st.selectbox(
            "Select cluster ID",
            options=cluster_summary_df["cluster_id"].tolist(),
            format_func=lambda cid: f"Cluster {cid}",
            key="selected_cluster_for_analysis"
        )

        selected_rows = cluster_tx[
            cluster_tx["cluster_id"] == selected_cluster
        ].copy()

        selected_summary = cluster_summary_df[
            cluster_summary_df["cluster_id"] == selected_cluster
        ].iloc[0]

        st.markdown("#### Selected Cluster Summary")

        s_col1, s_col2, s_col3, s_col4 = st.columns(4)

        s_col1.metric("Accounts", int(selected_summary["accounts"]))
        s_col2.metric("Transactions", int(selected_summary["transactions"]))
        s_col3.metric("Flagged Transactions", int(selected_summary["flagged_transactions"]))
        s_col4.metric("Amount Involved", f"₹{selected_summary['total_amount']:,.2f}")

        # ----------------------------------------------------
        # CLUSTER NETWORK
        # ----------------------------------------------------

        st.markdown("#### Cluster Transaction Network")

        render_interactive_network(
            selected_rows,
            title=f"Cluster {selected_cluster} Network"
        )

        # ----------------------------------------------------
        # CYCLE ANALYSIS
        # ----------------------------------------------------

        st.markdown("#### Circular Money-Flow Patterns")

        selected_directed = nx.DiGraph()

        selected_directed.add_edges_from(
            selected_rows[["nameOrig", "nameDest"]]
            .itertuples(index=False, name=None)
        )

        detected_cycles = []

        if selected_directed.number_of_nodes() <= 100:
            try:
                detected_cycles = list(
                    nx.simple_cycles(selected_directed)
                )[:1000]
            except Exception:
                detected_cycles = []

        if detected_cycles:

            cycle_table = pd.DataFrame({
                "Cycle Number": range(1, len(detected_cycles) + 1),
                "Account Path": [
                    " → ".join(cycle + [cycle[0]])
                    for cycle in detected_cycles
                ]
            })

            st.dataframe(
                cycle_table,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info(
                "No directed cycles detected, or cycle analysis was limited."
            )

        # ----------------------------------------------------
        # FUNNEL ANALYSIS
        # ----------------------------------------------------

        st.markdown("#### Funnel / Multiple-Sender Patterns")

        funnel_stats = selected_rows.groupby("nameDest").agg(
            transaction_count=("nameOrig", "count"),
            unique_senders=("nameOrig", "nunique"),
            amount_received=("amount", "sum"),
            flagged_transactions=("predicted_fraud", "sum")
        ).reset_index().rename(columns={"nameDest": "receiver"})

        funnel_stats = funnel_stats[
            funnel_stats["unique_senders"] >= 2
        ].sort_values(
            ["unique_senders", "flagged_transactions", "amount_received"],
            ascending=False
        )

        if len(funnel_stats):
            st.dataframe(
                funnel_stats,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No multiple-sender funnel pattern detected.")

        # ----------------------------------------------------
        # SELECTED CLUSTER TRANSACTIONS
        # ----------------------------------------------------

        st.markdown("#### Transactions in Selected Cluster")

        st.dataframe(
            selected_rows,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Cluster Investigation Report",
            data=cluster_summary_df.to_csv(index=False).encode("utf-8"),
            file_name="fraudgraph_cluster_report.csv",
            mime="text/csv",
            key="download_cluster_report"
        )

        st.download_button(
            "Download Selected Cluster Transactions",
            data=selected_rows.to_csv(index=False).encode("utf-8"),
            file_name=f"fraudgraph_cluster_{selected_cluster}_transactions.csv",
            mime="text/csv",
            key="download_selected_cluster_transactions"
        )

    else:
        st.info("No connected clusters found.")
        # ============================================================
# PAGE 5 — MODEL EXPLAINABILITY (DYNAMIC SHAP)
# ============================================================

elif page == "Model Explainability":

    st.title("🧠 Model Explainability — SHAP")

    st.markdown(
        "Explore how FraudGraph's trained XGBoost model scores transactions. "
        "SHAP explanations describe model contributions, not causation."
    )

    if not ARTIFACTS_LOADED:

        st.error("Model artifacts are unavailable. SHAP analysis cannot run.")

    else:

        st.metric("Decision Threshold", f"{THRESHOLD:.6f}")

        st.caption("Model: " + metadata.get("model_type", "XGBoost"))

        st.write("Model features:")
        st.code("\n".join(MODEL_FEATURES))

        shap_file = st.file_uploader(
            "Upload CSV for SHAP analysis",
            type=["csv"],
            key="shap_upload"
        )

        if shap_file is None:

            st.info(
                "Upload transaction rows to calculate explanations. "
                "Required: step, type, amount, oldbalanceOrg, oldbalanceDest. "
                "Receiver history is calculated when possible."
            )

        else:

            try:

                shap_raw = pd.read_csv(shap_file)

                required_shap = [
                    "step", "type", "amount",
                    "oldbalanceOrg", "oldbalanceDest"
                ]

                missing_shap = [
                    c for c in required_shap if c not in shap_raw.columns
                ]

                if missing_shap:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_shap)
                    )

                else:

                    shap_raw = add_receiver_history(shap_raw)

                    st.write("Uploaded data preview")
                    st.dataframe(shap_raw.head(), use_container_width=True)

                    sample_limit = min(len(shap_raw), 300)

                    if len(shap_raw) > sample_limit:
                        st.caption(
                            f"Global SHAP plots use {sample_limit} rows."
                        )

                    shap_sample = shap_raw.head(sample_limit).copy()

                    X_shap = prepare_model_input(shap_sample)

                    with st.spinner("Calculating SHAP values..."):

                        explainer = load_shap_explainer(model)
                        explanation = explainer(X_shap)

                    shap_values = explanation.values

                    if (
                        isinstance(shap_values, np.ndarray)
                        and shap_values.ndim == 3
                    ):

                        shap_values = (
                            shap_values[:, :, 1]
                            if shap_values.shape[-1] > 1
                            else shap_values[:, :, 0]
                        )

                    st.divider()
                    st.subheader("Global Feature Importance")

                    importance = pd.DataFrame({
                        "Feature": MODEL_FEATURES,
                        "Mean Absolute SHAP": np.mean(
                            np.abs(shap_values), axis=0
                        )
                    }).sort_values(
                        "Mean Absolute SHAP",
                        ascending=True
                    )

                    fig_imp, ax_imp = plt.subplots(
                        figsize=(9, max(4, len(MODEL_FEATURES) * 0.42))
                    )

                    ax_imp.barh(
                        importance["Feature"],
                        importance["Mean Absolute SHAP"]
                    )

                    ax_imp.set_xlabel("Mean absolute SHAP value")
                    ax_imp.set_title("Global Feature Importance")

                    fig_imp.tight_layout()

                    st.pyplot(fig_imp)
                    plt.close(fig_imp)

                    st.dataframe(
                        importance.sort_values(
                            "Mean Absolute SHAP",
                            ascending=False
                        ),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("SHAP Summary Plot")

                    fig_summary = plt.figure(figsize=(10, 6))

                    shap.summary_plot(
                        shap_values,
                        X_shap,
                        show=False
                    )

                    plt.tight_layout()

                    st.pyplot(fig_summary)
                    plt.close(fig_summary)

                    st.divider()
                    st.subheader("Individual Transaction Explanation")

                    selected_index = st.selectbox(
                        "Choose a row from the uploaded sample",
                        options=list(range(len(shap_sample))),
                        format_func=lambda i: (
                            f"Row {i + 1} "
                            f"(CSV index: {shap_sample.index[i]})"
                        )
                    )

                    selected_raw = shap_sample.iloc[
                        [selected_index]
                    ].copy()

                    selected_X = X_shap.iloc[
                        [selected_index]
                    ].copy()

                    selected_probability = float(
                        model.predict_proba(selected_X)[0, 1]
                    )

                    selected_flag = selected_probability >= THRESHOLD

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Fraud Probability",
                        f"{selected_probability:.2%}"
                    )

                    c2.metric(
                        "Model Decision",
                        "FLAGGED" if selected_flag else "NOT FLAGGED"
                    )

                    st.dataframe(
                        selected_raw,
                        use_container_width=True
                    )

                    st.caption(
                        "The waterfall plot shows SHAP contributions to the "
                        "model's output. For this binary classifier, these "
                        "typically represent raw log-odds rather than direct "
                        "percentage-point changes in fraud probability."
                    )

                    try:

                        selected_exp = explanation[selected_index]

                        fig_waterfall = plt.figure(figsize=(10, 6))

                        shap.plots.waterfall(
                            selected_exp,
                            show=False,
                            max_display=len(MODEL_FEATURES)
                        )

                        plt.tight_layout()

                        st.pyplot(plt.gcf())
                        plt.close(plt.gcf())

                    except Exception as waterfall_error:

                        st.warning(
                            f"Could not render waterfall plot: "
                            f"{waterfall_error}"
                        )

                        contributions = pd.DataFrame({
                            "Feature": MODEL_FEATURES,
                            "SHAP Contribution": shap_values[selected_index]
                        }).sort_values(
                            "SHAP Contribution",
                            key=lambda s: s.abs(),
                            ascending=False
                        )

                        st.dataframe(
                            contributions,
                            use_container_width=True,
                            hide_index=True
                        )

                    st.info(
                        "SHAP explains model behavior for these inputs. "
                        "It is not a causal explanation or proof of fraud."
                    )

            except Exception as shap_error:

                st.error(f"SHAP analysis failed: {shap_error}")


# ============================================================
# PAGE 6 — CASE REPORT GENERATOR
# ============================================================

elif page == "Case Report Generator":

    st.title("📄 Cluster Investigation Case Report")

    st.markdown(
        "Generate a text investigation report from a transaction CSV. "
        "Cycles and multiple-sender funnels are structural indicators, "
        "not proof of fraud."
    )

    uploaded_case_file = st.file_uploader(
        "Upload transaction CSV for case reporting",
        type=["csv"],
        key="case_report_upload"
    )

    if uploaded_case_file is not None:

        try:
            case_data = pd.read_csv(uploaded_case_file)

        except Exception as e:

            st.error(f"Could not read CSV: {e}")
            case_data = None

        if case_data is not None:

            required_case_columns = [
                "nameOrig", "nameDest", "amount"
            ]

            missing_case_columns = [
                c for c in required_case_columns
                if c not in case_data.columns
            ]

            if missing_case_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_case_columns)
                )

            else:

                st.subheader("Uploaded Transaction Preview")

                st.dataframe(
                    case_data.head(),
                    use_container_width=True
                )

                cluster_id = st.text_input(
                    "Cluster ID",
                    value="CLUSTER-001"
                )

                analyst_name = st.text_input(
                    "Analyst",
                    value="FraudGraph"
                )

                case_status = st.selectbox(
                    "Case Status",
                    [
                        "Under Investigation",
                        "Open",
                        "Escalated",
                        "Closed"
                    ]
                )

                analyst_notes = st.text_area(
                    "Analysis Notes",
                    placeholder=(
                        "Summarize observations and next steps..."
                    )
                )

                # ------------------------------------------------
                # CYCLE ANALYSIS
                # ------------------------------------------------

                directed_case_graph = nx.DiGraph()

                directed_case_graph.add_edges_from(
                    case_data[["nameOrig", "nameDest"]]
                    .astype(str)
                    .itertuples(index=False, name=None)
                )

                detected_case_cycles = []

                if directed_case_graph.number_of_nodes() <= 100:

                    try:

                        detected_case_cycles = list(
                            nx.simple_cycles(directed_case_graph)
                        )[:1000]

                    except Exception:

                        detected_case_cycles = []

                cycle_account_set = set()

                for cycle in detected_case_cycles:
                    cycle_account_set.update(cycle)

                cycle_edges = set()

                for cycle in detected_case_cycles:

                    cycle_path = cycle + [cycle[0]]

                    cycle_edges.update(
                        (cycle_path[i], cycle_path[i + 1])
                        for i in range(len(cycle_path) - 1)
                    )

                case_data = case_data.copy()

                case_data["Cycle Evidence"] = case_data.apply(
                    lambda row: (
                        "Yes"
                        if (
                            str(row["nameOrig"]),
                            str(row["nameDest"])
                        ) in cycle_edges
                        else "No"
                    ),
                    axis=1
                )

                # ------------------------------------------------
                # FUNNEL ANALYSIS
                # ------------------------------------------------

                receiver_stats = case_data.groupby("nameDest").agg(
                    unique_senders=("nameOrig", "nunique"),
                    transaction_count=("nameOrig", "count"),
                    total_received=("amount", "sum")
                ).reset_index()

                funnel_candidates = receiver_stats[
                    receiver_stats["unique_senders"] >= 3
                ].copy()

                funnel_receiver_set = set(
                    funnel_candidates["nameDest"].astype(str)
                )

                case_data["Funnel Evidence"] = (
                    case_data["nameDest"].astype(str).map(
                        lambda receiver: (
                            "Yes"
                            if receiver in funnel_receiver_set
                            else "No"
                        )
                    )
                )

                case_data["Investigation Pattern"] = case_data.apply(
                    lambda row: (
                        "Cycle + Funnel"
                        if (
                            row["Cycle Evidence"] == "Yes"
                            and row["Funnel Evidence"] == "Yes"
                        )
                        else "Cycle"
                        if row["Cycle Evidence"] == "Yes"
                        else "Funnel"
                        if row["Funnel Evidence"] == "Yes"
                        else "No identified structural pattern"
                    ),
                    axis=1
                )

                # ------------------------------------------------
                # MODEL FLAGS
                # ------------------------------------------------

                flagged_column = next(
                    (
                        c for c in [
                            "predicted_fraud",
                            "prediction",
                            "fraud_prediction",
                            "isFraud",
                            "fraud_flag"
                        ]
                        if c in case_data.columns
                    ),
                    None
                )

                probability_column = next(
                    (
                        c for c in [
                            "fraud_probability",
                            "probability",
                            "risk_score"
                        ]
                        if c in case_data.columns
                    ),
                    None
                )

                if flagged_column is not None:

                    flagged_values = pd.to_numeric(
                        case_data[flagged_column],
                        errors="coerce"
                    ).fillna(0)

                    flagged_rows = case_data[
                        flagged_values == 1
                    ]

                else:

                    flagged_rows = case_data.iloc[0:0]

                cycle_tagged = case_data[
                    case_data["Cycle Evidence"] == "Yes"
                ]

                funnel_tagged = case_data[
                    case_data["Funnel Evidence"] == "Yes"
                ]

                # ------------------------------------------------
                # SUMMARY
                # ------------------------------------------------

                st.subheader("Case Summary")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Transactions", f"{len(case_data):,}")

                c2.metric(
                    "Unique Accounts",
                    f"{len(set(case_data['nameOrig'].astype(str)) | set(case_data['nameDest'].astype(str))):,}"
                )

                c3.metric(
                    "Detected Cycles",
                    f"{len(detected_case_cycles):,}"
                )

                c4.metric(
                    "Funnel Candidates",
                    f"{len(funnel_candidates):,}"
                )

                # ------------------------------------------------
                # CYCLE TABLE
                # ------------------------------------------------

                st.subheader("Cycle Analysis")

                if detected_case_cycles:

                    cycle_table = pd.DataFrame({
                        "Cycle Number": range(
                            1, len(detected_case_cycles) + 1
                        ),
                        "Account Path": [
                            " → ".join(cycle + [cycle[0]])
                            for cycle in detected_case_cycles
                        ]
                    })

                    st.dataframe(
                        cycle_table,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No directed cycles detected, or analysis was limited."
                    )

                # ------------------------------------------------
                # FUNNEL TABLE
                # ------------------------------------------------

                st.subheader("Funnel Analysis (3+ Unique Senders)")

                if not funnel_candidates.empty:

                    st.dataframe(
                        funnel_candidates.rename(
                            columns={"nameDest": "Account"}
                        ),
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No funnel candidates detected using the 3-sender rule."
                    )

                # ------------------------------------------------
                # PATTERN TABLE
                # ------------------------------------------------

                st.subheader("Pattern-Associated Transactions")

                st.dataframe(
                    case_data[
                        case_data["Investigation Pattern"]
                        != "No identified structural pattern"
                    ],
                    use_container_width=True
                )

                st.subheader("All Transaction Evidence")

                st.dataframe(
                    case_data,
                    use_container_width=True
                )

                # ------------------------------------------------
                # GENERATE REPORT
                # ------------------------------------------------

                if st.button(
                    "Generate Case Report",
                    key="generate_case_report"
                ):

                    import datetime

                    case_reference = "FG-" + datetime.datetime.now().strftime(
                        "%Y%m%d-%H%M%S"
                    )

                    unique_accounts = (
                        set(case_data["nameOrig"].astype(str))
                        | set(case_data["nameDest"].astype(str))
                    )

                    total_amount = pd.to_numeric(
                        case_data["amount"],
                        errors="coerce"
                    ).fillna(0).sum()

                    flagged_amount = (
                        pd.to_numeric(
                            flagged_rows["amount"],
                            errors="coerce"
                        ).fillna(0).sum()
                        if not flagged_rows.empty
                        else 0
                    )

                    average_probability = (
                        pd.to_numeric(
                            case_data[probability_column],
                            errors="coerce"
                        ).mean()
                        if probability_column
                        else None
                    )

                    report_lines = [
                        "=" * 60,
                        "FRAUDGRAPH — CLUSTER INVESTIGATION CASE REPORT",
                        "=" * 60,
                        "",
                        "CASE INFORMATION",
                        "-" * 60,
                        f"Case Reference: {case_reference}",
                        f"Generated Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                        f"Analyst: {analyst_name}",
                        f"Case Status: {case_status}",
                        f"Cluster ID: {cluster_id}",
                        "",
                        "CLUSTER OVERVIEW",
                        "-" * 60,
                        f"Total Transactions: {len(case_data)}",
                        f"Unique Accounts: {len(unique_accounts)}",
                        f"Total Transaction Amount: ₹{total_amount:,.2f}",
                        f"Model-Flagged Transactions: {len(flagged_rows)}",
                        f"Flagged Transaction Amount: ₹{flagged_amount:,.2f}",
                        f"Transactions in Detected Cycles: {len(cycle_tagged)}",
                        f"Transactions Received by Funnel Accounts: {len(funnel_tagged)}",
                        f"Detected Cycles: {len(detected_case_cycles)}",
                        f"Funnel Candidates: {len(funnel_candidates)}"
                    ]

                    if (
                        average_probability is not None
                        and pd.notna(average_probability)
                    ):

                        report_lines.append(
                            f"Mean Model Score/Probability: {average_probability:.6f}"
                        )

                    report_lines.extend([
                        "",
                        "CYCLE ANALYSIS",
                        "-" * 60,
                        f"Detected Cycles: {len(detected_case_cycles)}",
                        f"Accounts Participating in Cycles: {len(cycle_account_set)}",
                        ""
                    ])

                    for i, cycle in enumerate(
                        detected_case_cycles, 1
                    ):

                        report_lines.append(
                            f"Cycle {i}: "
                            + " -> ".join(cycle + [cycle[0]])
                        )

                    report_lines.extend([
                        "",
                        "FUNNEL ANALYSIS",
                        "-" * 60,
                        f"Funnel Candidates: {len(funnel_candidates)}",
                        "Rule: At least 3 unique senders per receiver",
                        ""
                    ])

                    for _, funnel in funnel_candidates.iterrows():

                        report_lines.extend([
                            f"Account: {funnel['nameDest']}",
                            f"Unique Senders: {int(funnel['unique_senders'])}",
                            f"Transactions Received: {int(funnel['transaction_count'])}",
                            f"Total Received: ₹{float(funnel['total_received']):,.2f}",
                            ""
                        ])

                    report_lines.extend([
                        "",
                        "ANALYST NOTES",
                        "-" * 60,
                        analyst_notes.strip() or "No analyst notes provided.",
                        "",
                        "PATTERN-ASSOCIATED TRANSACTIONS",
                        "-" * 60,
                        cycle_tagged.to_string(index=False),
                        "",
                        "ALL TRANSACTION EVIDENCE",
                        "-" * 60,
                        case_data.to_string(index=False),
                        "",
                        "INVESTIGATION LIMITATIONS",
                        "-" * 60,
                        "Cycle and funnel detection are structural heuristics.",
                        "Cycle detection uses a directed graph.",
                        "Funnel candidates require at least 3 distinct senders.",
                        "Pattern-tagged transactions are investigative indicators.",
                        "Model predictions and graph patterns do not prove criminal activity.",
                        "Independent verification is required.",
                        "",
                        "=" * 60,
                        "END OF CASE REPORT",
                        "=" * 60
                    ])

                    report_text = "\n".join(report_lines)

                    st.success("Case report generated.")

                    st.text_area(
                        "Generated Case Report",
                        value=report_text,
                        height=500
                    )

                    st.download_button(
                        "Download Case Report (.txt)",
                        data=report_text.encode("utf-8"),
                        file_name=f"{case_reference}_case_report.txt",
                        mime="text/plain",
                        key="download_integrated_case_report"
                    )


# ============================================================
# FOOTER
# ============================================================
# ============================================================
# PHASE 27 — FRAUD PATTERN ANALYTICS
# ============================================================
# ============================================================
# PHASE 28 — GRAPH INTELLIGENCE
# ============================================================

elif page == "Graph Intelligence":

    st.title("🕸️ Advanced Graph Intelligence")

    st.markdown("""
    Analyze the structural importance of financial accounts,
    identify suspicious network hubs, discover communities,
    and rank accounts using graph-based intelligence.
    """)

    graph_file = st.file_uploader(
        "Upload transaction CSV for Graph Intelligence",
        type=["csv"],
        key="graph_intelligence_upload"
    )

    if graph_file is not None:

        try:

            graph_raw = pd.read_csv(graph_file)

            graph_required_columns = [
                "nameOrig",
                "nameDest",
                "step",
                "type",
                "amount",
                "oldbalanceOrg",
                "oldbalanceDest"
            ]

            graph_missing_columns = [
                col for col in graph_required_columns
                if col not in graph_raw.columns
            ]

            if graph_missing_columns:

                st.error(
                    "Missing columns: "
                    + ", ".join(graph_missing_columns)
                )

            elif graph_raw.empty:

                st.warning("The uploaded dataset is empty.")

            else:

                st.subheader("Dataset Preview")

                st.dataframe(
                    graph_raw.head(10),
                    use_container_width=True,
                    hide_index=True
                )

                st.info(
                    "For performance, graph calculations use a maximum "
                    "of 15,000 transactions from the uploaded dataset."
                )

                if st.button(
                    "🧠 Run Graph Intelligence",
                    key="graph_intelligence_run"
                ):

                    with st.spinner(
                        "Generating predictions and graph intelligence..."
                    ):

                        # ----------------------------------------
                        # 1. PREPARE TRANSACTION DATA
                        # ----------------------------------------

                        graph_working = graph_raw.copy()

                        graph_working = (
                            add_receiver_history(graph_working)
                        )

                        graph_predictions = predict_transactions(
                            graph_working
                        )

                        graph_predictions = (
                            graph_predictions.copy()
                        )

                        # ----------------------------------------
                        # 2. LIMIT GRAPH SIZE
                        # ----------------------------------------

                        graph_data = graph_predictions.head(
                            15000
                        ).copy()

                        # ----------------------------------------
                        # 3. CREATE TRANSACTION NETWORK
                        # ----------------------------------------

                        graph_network = nx.DiGraph()

                        for _, row in graph_data.iterrows():

                            sender = str(row["nameOrig"])

                            receiver = str(row["nameDest"])

                            graph_network.add_edge(
                                sender,
                                receiver,
                                amount=float(row["amount"]),
                                fraud_probability=float(
                                    row["fraud_probability"]
                                ),
                                predicted_fraud=int(
                                    row["predicted_fraud"]
                                )
                            )

                        # ----------------------------------------
                        # 4. BASIC NETWORK STATISTICS
                        # ----------------------------------------

                        total_graph_nodes = (
                            graph_network.number_of_nodes()
                        )

                        total_graph_edges = (
                            graph_network.number_of_edges()
                        )

                        graph_undirected = (
                            graph_network.to_undirected()
                        )

                        graph_components = list(
                            nx.connected_components(
                                graph_undirected
                            )
                        )

                        graph_component_count = len(
                            graph_components
                        )

                        # ----------------------------------------
                        # 5. CENTRALITY ANALYSIS
                        # ----------------------------------------

                        graph_in_degree = dict(
                            graph_network.in_degree()
                        )

                        graph_out_degree = dict(
                            graph_network.out_degree()
                        )

                        graph_degree_centrality = (
                            nx.degree_centrality(
                                graph_network
                            )
                        )

                        graph_pagerank = nx.pagerank(
                            graph_network,
                            max_iter=100
                        )

                        # ----------------------------------------
                        # 6. COMMUNITY DETECTION
                        # ----------------------------------------

                        if total_graph_nodes > 1:

                            graph_communities = (
                                list(
                                    nx.community
                                    .greedy_modularity_communities(
                                        graph_undirected
                                    )
                                )
                            )

                        else:

                            graph_communities = [
                                set(graph_network.nodes())
                            ]

                        graph_community_mapping = {}

                        for community_id, community in enumerate(
                            graph_communities,
                            start=1
                        ):

                            for account in community:

                                graph_community_mapping[
                                    account
                                ] = community_id

                        # ----------------------------------------
                        # 7. ACCOUNT FRAUD ACTIVITY
                        # ----------------------------------------

                        graph_account_stats = {}

                        for _, row in graph_data.iterrows():

                            sender = str(row["nameOrig"])

                            receiver = str(row["nameDest"])

                            probability = float(
                                row["fraud_probability"]
                            )

                            flagged = int(
                                row["predicted_fraud"]
                            )

                            amount = float(row["amount"])

                            for account in [
                                sender,
                                receiver
                            ]:

                                if account not in (
                                    graph_account_stats
                                ):

                                    graph_account_stats[
                                        account
                                    ] = {
                                        "transactions": 0,
                                        "flagged": 0,
                                        "probability_sum": 0.0,
                                        "amount_sum": 0.0
                                    }

                                graph_account_stats[
                                    account
                                ]["transactions"] += 1

                                graph_account_stats[
                                    account
                                ]["flagged"] += flagged

                                graph_account_stats[
                                    account
                                ]["probability_sum"] += (
                                    probability
                                )

                                graph_account_stats[
                                    account
                                ]["amount_sum"] += amount

                        # ----------------------------------------
                        # 8. BUILD ACCOUNT RANKING TABLE
                        # ----------------------------------------

                        graph_account_rows = []

                        for account in graph_network.nodes():

                            account_stats = (
                                graph_account_stats.get(
                                    account,
                                    {}
                                )
                            )

                            transaction_count = (
                                account_stats.get(
                                    "transactions",
                                    0
                                )
                            )

                            flagged_count = (
                                account_stats.get(
                                    "flagged",
                                    0
                                )
                            )

                            average_probability = (

                                account_stats.get(
                                    "probability_sum",
                                    0
                                ) / transaction_count

                                if transaction_count
                                else 0
                            )

                            flagged_ratio = (

                                flagged_count
                                / transaction_count

                                if transaction_count
                                else 0
                            )

                            graph_account_rows.append({

                                "Account": account,

                                "Incoming Transactions": (
                                    graph_in_degree.get(
                                        account,
                                        0
                                    )
                                ),

                                "Outgoing Transactions": (
                                    graph_out_degree.get(
                                        account,
                                        0
                                    )
                                ),

                                "Degree Centrality": (
                                    graph_degree_centrality.get(
                                        account,
                                        0
                                    )
                                ),

                                "PageRank": (
                                    graph_pagerank.get(
                                        account,
                                        0
                                    )
                                ),

                                "Flagged Transactions": (
                                    flagged_count
                                ),

                                "Flagged Ratio": (
                                    flagged_ratio
                                ),

                                "Average Fraud Probability": (
                                    average_probability
                                ),

                                "Community": (
                                    graph_community_mapping.get(
                                        account,
                                        0
                                    )
                                )

                            })

                        graph_account_df = pd.DataFrame(
                            graph_account_rows
                        )

                        # ----------------------------------------
                        # 9. NORMALIZE GRAPH RANKING FEATURES
                        # ----------------------------------------

                        def graph_normalize(series):

                            maximum = series.max()

                            if maximum == 0:

                                return series * 0

                            return series / maximum

                        graph_account_df[
                            "Normalized PageRank"
                        ] = graph_normalize(
                            graph_account_df["PageRank"]
                        )

                        graph_account_df[
                            "Normalized Degree"
                        ] = graph_normalize(
                            graph_account_df[
                                "Degree Centrality"
                            ]
                        )

                        graph_account_df[
                            "Normalized Flagged Ratio"
                        ] = graph_normalize(
                            graph_account_df[
                                "Flagged Ratio"
                            ]
                        )

                        graph_account_df[
                            "Normalized Fraud Probability"
                        ] = graph_normalize(
                            graph_account_df[
                                "Average Fraud Probability"
                            ]
                        )

                        # ----------------------------------------
                        # 10. COMBINED GRAPH RISK SCORE
                        # ----------------------------------------

                        graph_account_df[
                            "Graph Risk Score"
                        ] = (

                            graph_account_df[
                                "Normalized PageRank"
                            ] * 0.25

                            +

                            graph_account_df[
                                "Normalized Degree"
                            ] * 0.15

                            +

                            graph_account_df[
                                "Normalized Flagged Ratio"
                            ] * 0.30

                            +

                            graph_account_df[
                                "Normalized Fraud Probability"
                            ] * 0.30

                        ) * 100

                        graph_account_df[
                            "Graph Risk Score"
                        ] = graph_account_df[
                            "Graph Risk Score"
                        ].round(2)

                        # ----------------------------------------
                        # 11. RISK LABELS
                        # ----------------------------------------

                        graph_account_df[
                            "Graph Risk Level"
                        ] = pd.cut(

                            graph_account_df[
                                "Graph Risk Score"
                            ],

                            bins=[
                                -0.01,
                                25,
                                50,
                                75,
                                100
                            ],

                            labels=[
                                "LOW",
                                "MEDIUM",
                                "HIGH",
                                "CRITICAL"
                            ],

                            include_lowest=True

                        )

                        graph_account_df[
                            "Graph Risk Level"
                        ] = graph_account_df[
                            "Graph Risk Level"
                        ].astype(str)

                        # ----------------------------------------
                        # 12. STORE RESULTS
                        # ----------------------------------------

                        st.session_state[
                            "graph_intelligence_accounts"
                        ] = graph_account_df

                        st.session_state[
                            "graph_intelligence_network"
                        ] = graph_network

                        st.session_state[
                            "graph_intelligence_communities"
                        ] = graph_communities

                        st.session_state[
                            "graph_intelligence_predictions"
                        ] = graph_data

                # --------------------------------------------
                # 13. DISPLAY RESULTS
                # --------------------------------------------

                if (
                    "graph_intelligence_accounts"
                    in st.session_state
                ):

                    graph_account_df = st.session_state[
                        "graph_intelligence_accounts"
                    ].copy()

                    graph_network = st.session_state[
                        "graph_intelligence_network"
                    ]

                    graph_communities = st.session_state[
                        "graph_intelligence_communities"
                    ]

                    # ----------------------------------------
                    # NETWORK OVERVIEW
                    # ----------------------------------------

                    st.divider()

                    st.subheader("🌐 Network Overview")

                    network_col1, network_col2, (
                        network_col3, network_col4
                    ) = st.columns(4)

                    network_col1.metric(
                        "Accounts",
                        f"{graph_network.number_of_nodes():,}"
                    )

                    network_col2.metric(
                        "Connections",
                        f"{graph_network.number_of_edges():,}"
                    )

                    network_col3.metric(
                        "Communities",
                        f"{len(graph_communities):,}"
                    )

                    network_col4.metric(
                        "Network Density",
                        f"{nx.density(graph_network):.6f}"
                    )

                    # ----------------------------------------
                    # CENTRALITY RANKING
                    # ----------------------------------------

                    st.divider()

                    st.subheader("⭐ Most Influential Accounts")

                    influential_accounts = (
                        graph_account_df.sort_values(
                            "PageRank",
                            ascending=False
                        ).head(20)
                    )

                    st.dataframe(
                        influential_accounts[
                            [
                                "Account",
                                "Incoming Transactions",
                                "Outgoing Transactions",
                                "Degree Centrality",
                                "PageRank",
                                "Community"
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("PageRank Distribution")

                    st.bar_chart(
                        influential_accounts.set_index(
                            "Account"
                        )["PageRank"]
                    )

                    # ----------------------------------------
                    # SUSPICIOUS HUBS
                    # ----------------------------------------

                    st.divider()

                    st.subheader("🚨 Suspicious Hub Accounts")

                    graph_account_df[
                        "Total Connections"
                    ] = (

                        graph_account_df[
                            "Incoming Transactions"
                        ]

                        +

                        graph_account_df[
                            "Outgoing Transactions"
                        ]

                    )

                    graph_hubs = graph_account_df.sort_values(
                        [
                            "Total Connections",
                            "Flagged Transactions"
                        ],
                        ascending=False
                    ).head(20)

                    st.dataframe(
                        graph_hubs[
                            [
                                "Account",
                                "Total Connections",
                                "Flagged Transactions",
                                "Flagged Ratio",
                                "Graph Risk Score",
                                "Graph Risk Level"
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.bar_chart(
                        graph_hubs.set_index(
                            "Account"
                        )["Total Connections"]
                    )

                    # ----------------------------------------
                    # COMMUNITY ANALYSIS
                    # ----------------------------------------

                    st.divider()

                    st.subheader("🧩 Community Analysis")

                    community_summary = (
                        graph_account_df.groupby(
                            "Community"
                        ).agg(

                            Accounts=("Account", "count"),

                            Flagged_Transactions=(
                                "Flagged Transactions",
                                "sum"
                            ),

                            Average_Risk_Score=(
                                "Graph Risk Score",
                                "mean"
                            ),

                            Average_PageRank=(
                                "PageRank",
                                "mean"
                            )

                        ).reset_index()
                    )

                    community_summary = (
                        community_summary.sort_values(
                            "Accounts",
                            ascending=False
                        )
                    )

                    st.dataframe(
                        community_summary.round(3),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Community Size")

                    st.bar_chart(
                        community_summary.set_index(
                            "Community"
                        )["Accounts"]
                    )

                    # ----------------------------------------
                    # GRAPH RISK RANKING
                    # ----------------------------------------

                    st.divider()

                    st.subheader("🎯 Graph Risk Ranking")

                    graph_ranked_accounts = (
                        graph_account_df.sort_values(
                            "Graph Risk Score",
                            ascending=False
                        ).head(25)
                    )

                    st.dataframe(
                        graph_ranked_accounts[
                            [
                                "Account",
                                "Graph Risk Score",
                                "Graph Risk Level",
                                "PageRank",
                                "Flagged Transactions",
                                "Average Fraud Probability",
                                "Community"
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Top Graph Risk Scores")

                    st.bar_chart(
                        graph_ranked_accounts.set_index(
                            "Account"
                        )["Graph Risk Score"]
                    )

                    # ----------------------------------------
                    # COMMUNITY FILTER
                    # ----------------------------------------

                    st.divider()

                    st.subheader("🔎 Investigate a Community")

                    selected_community = st.selectbox(
                        "Select Community",
                        sorted(
                            graph_account_df[
                                "Community"
                            ].unique()
                        ),
                        key="graph_community_selector"
                    )

                    selected_community_accounts = (
                        graph_account_df[
                            graph_account_df[
                                "Community"
                            ] == selected_community
                        ].sort_values(
                            "Graph Risk Score",
                            ascending=False
                        )
                    )

                    st.dataframe(
                        selected_community_accounts[
                            [
                                "Account",
                                "Graph Risk Score",
                                "Graph Risk Level",
                                "Flagged Transactions",
                                "PageRank",
                                "Incoming Transactions",
                                "Outgoing Transactions"
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    # ----------------------------------------
                    # DOWNLOAD
                    # ----------------------------------------

                    st.divider()

                    st.subheader("📥 Export Graph Intelligence")

                    st.download_button(
                        "Download Graph Intelligence Report",

                        data=graph_account_df.to_csv(
                            index=False
                        ).encode("utf-8"),

                        file_name=(
                            "fraudgraph_graph_intelligence.csv"
                        ),

                        mime="text/csv",

                        key="graph_intelligence_download"
                    )

                    st.success(
                        "Graph Intelligence analysis completed."
                    )

                    st.caption(
                        "Graph risk scores are analytical rankings, "
                        "not confirmed fraud classifications. "
                        "Community detection and graph metrics are "
                        "computed on the selected transaction sample."
                    )

        except Exception as graph_error:

            st.error(
                f"Graph Intelligence failed: {graph_error}"
            )

elif page == "Fraud Analytics":

    st.title("📈 Fraud Pattern Analytics")

    st.markdown("""
    Analyze transaction behavior, fraud distribution, transaction types,
    flagged amounts, and suspicious transaction trends using FraudGraph
    model predictions.
    """)

    st.info(
        "Upload a transaction CSV containing: step, type, amount, "
        "oldbalanceOrg, oldbalanceDest. Receiver history is calculated "
        "automatically when possible."
    )

    analytics_file = st.file_uploader(
        "Upload CSV for Fraud Analytics",
        type=["csv"],
        key="fraud_analytics_upload"
    )

    if analytics_file is not None:

        try:

            analytics_raw = pd.read_csv(analytics_file)

            required_analytics_columns = [
                "step",
                "type",
                "amount",
                "oldbalanceOrg",
                "oldbalanceDest"
            ]

            missing_analytics_columns = [
                column
                for column in required_analytics_columns
                if column not in analytics_raw.columns
            ]

            if missing_analytics_columns:

                st.error(
                    "Missing columns: "
                    + ", ".join(missing_analytics_columns)
                )

            elif analytics_raw.empty:

                st.warning("The uploaded CSV contains no transactions.")

            else:

                st.subheader("Uploaded Dataset Preview")

                st.dataframe(
                    analytics_raw.head(10),
                    use_container_width=True,
                    hide_index=True
                )

                if st.button(
                    "🚀 Generate Fraud Analytics",
                    key="fraud_analytics_run"
                ):

                    with st.spinner(
                        "Preparing transactions and generating predictions..."
                    ):

                        analytics_prepared = add_receiver_history(
                            analytics_raw
                        )

                        analytics_result = predict_transactions(
                            analytics_prepared
                        )

                        st.session_state["fraud_analytics_result"] = (
                            analytics_result
                        )

                if "fraud_analytics_result" in st.session_state:

                    analytics_result = st.session_state[
                        "fraud_analytics_result"
                    ].copy()

                    analytics_flagged = analytics_result[
                        analytics_result["predicted_fraud"] == 1
                    ].copy()

                    analytics_normal = analytics_result[
                        analytics_result["predicted_fraud"] == 0
                    ].copy()

                    total_transactions = len(analytics_result)

                    total_flagged = len(analytics_flagged)

                    flagged_rate = (
                        total_flagged / total_transactions * 100
                        if total_transactions else 0
                    )

                    total_amount = analytics_result["amount"].sum()

                    flagged_amount = analytics_flagged["amount"].sum()

                    # ------------------------------------------------
                    # 1. OVERALL FRAUD METRICS
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("📊 Overall Fraud Statistics")

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric(
                        "Total Transactions",
                        f"{total_transactions:,}"
                    )

                    col2.metric(
                        "Flagged Transactions",
                        f"{total_flagged:,}"
                    )

                    col3.metric(
                        "Flagged Rate",
                        f"{flagged_rate:.2f}%"
                    )

                    col4.metric(
                        "Total Transaction Amount",
                        f"₹{total_amount:,.2f}"
                    )

                    col5, col6, col7, col8 = st.columns(4)

                    col5.metric(
                        "Flagged Amount",
                        f"₹{flagged_amount:,.2f}"
                    )

                    col6.metric(
                        "Non-Flagged Transactions",
                        f"{len(analytics_normal):,}"
                    )

                    col7.metric(
                        "Average Flagged Amount",
                        f"₹{analytics_flagged['amount'].mean():,.2f}"
                        if total_flagged else "₹0.00"
                    )

                    col8.metric(
                        "Decision Threshold",
                        f"{THRESHOLD:.6f}"
                    )

                    # ------------------------------------------------
                    # 2. FRAUD DISTRIBUTION
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("🚨 Fraud vs Non-Fraud Distribution")

                    fraud_distribution = pd.DataFrame({
                        "Transaction Category": [
                            "Not Flagged",
                            "Flagged"
                        ],
                        "Transactions": [
                            len(analytics_normal),
                            len(analytics_flagged)
                        ]
                    })

                    st.bar_chart(
                        fraud_distribution.set_index(
                            "Transaction Category"
                        )
                    )

                    distribution_col1, distribution_col2 = (
                        st.columns(2)
                    )

                    with distribution_col1:

                        st.metric(
                            "Not Flagged",
                            f"{len(analytics_normal):,}"
                        )

                    with distribution_col2:

                        st.metric(
                            "Flagged",
                            f"{len(analytics_flagged):,}"
                        )

                    # ------------------------------------------------
                    # 3. RISK LEVEL DISTRIBUTION
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("🎯 Risk Level Distribution")

                    risk_distribution = (
                        analytics_result["risk_level"]
                        .value_counts()
                        .reindex(
                            ["HIGH RISK", "LOW RISK"],
                            fill_value=0
                        )
                    )

                    risk_distribution_df = (
                        risk_distribution.rename_axis("Risk Level")
                        .reset_index(name="Transactions")
                    )

                    st.bar_chart(
                        risk_distribution.set_axis(
                            ["HIGH RISK", "LOW RISK"]
                        )
                    )

                    st.dataframe(
                        risk_distribution_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    # ------------------------------------------------
                    # 4. TRANSACTION TYPE ANALYSIS
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("💳 Transaction Type Analysis")

                    type_analysis = analytics_result.groupby(
                        "type"
                    ).agg(
                        total_transactions=("amount", "count"),
                        total_amount=("amount", "sum"),
                        flagged_transactions=("predicted_fraud", "sum")
                    ).reset_index()

                    type_analysis["flagged_rate"] = (
                        type_analysis["flagged_transactions"]
                        / type_analysis["total_transactions"]
                        * 100
                    )

                    type_analysis["average_amount"] = (
                        type_analysis["total_amount"]
                        / type_analysis["total_transactions"]
                    )

                    st.dataframe(
                        type_analysis.round(2),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Flagged Transactions by Type")

                    st.bar_chart(
                        type_analysis.set_index("type")[
                            "flagged_transactions"
                        ]
                    )

                    st.subheader("Transaction Amount by Type")

                    st.bar_chart(
                        type_analysis.set_index("type")[
                            "total_amount"
                        ]
                    )

                    st.subheader("Flagged Rate by Transaction Type")

                    st.bar_chart(
                        type_analysis.set_index("type")[
                            "flagged_rate"
                        ]
                    )

                    # ------------------------------------------------
                    # 5. AMOUNT COMPARISON
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("💰 Transaction Amount Comparison")

                    amount_comparison = pd.DataFrame({
                        "Category": [
                            "Not Flagged",
                            "Flagged"
                        ],
                        "Mean Amount": [
                            analytics_normal["amount"].mean()
                            if len(analytics_normal) else 0,
                            analytics_flagged["amount"].mean()
                            if len(analytics_flagged) else 0
                        ],
                        "Median Amount": [
                            analytics_normal["amount"].median()
                            if len(analytics_normal) else 0,
                            analytics_flagged["amount"].median()
                            if len(analytics_flagged) else 0
                        ],
                        "Total Amount": [
                            analytics_normal["amount"].sum(),
                            analytics_flagged["amount"].sum()
                        ]
                    })

                    st.dataframe(
                        amount_comparison.round(2),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Average Amount Comparison")

                    st.bar_chart(
                        amount_comparison.set_index("Category")[
                            "Mean Amount"
                        ]
                    )

                    # ------------------------------------------------
                    # 6. TIME / STEP ANALYSIS
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("⏱️ Fraud Activity Over Time")

                    time_analysis = analytics_result.groupby(
                        "step"
                    ).agg(
                        total_transactions=("amount", "count"),
                        flagged_transactions=("predicted_fraud", "sum"),
                        total_amount=("amount", "sum")
                    ).reset_index()

                    time_analysis["flagged_rate"] = (
                        time_analysis["flagged_transactions"]
                        / time_analysis["total_transactions"]
                        * 100
                    )

                    st.subheader("Transactions Over Time")

                    st.line_chart(
                        time_analysis.set_index("step")[
                            "total_transactions"
                        ]
                    )

                    st.subheader("Flagged Transactions Over Time")

                    st.line_chart(
                        time_analysis.set_index("step")[
                            "flagged_transactions"
                        ]
                    )

                    st.subheader("Flagged Rate Over Time")

                    st.line_chart(
                        time_analysis.set_index("step")[
                            "flagged_rate"
                        ]
                    )

                    st.subheader("Time-Based Analysis Table")

                    st.dataframe(
                        time_analysis.round(2),
                        use_container_width=True,
                        hide_index=True
                    )

                    # ------------------------------------------------
                    # 7. FLAGGED TRANSACTION INVESTIGATION
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("🔴 Flagged Transaction Investigation")

                    if not analytics_flagged.empty:

                        flagged_display = analytics_flagged.sort_values(
                            "fraud_probability",
                            ascending=False
                        )

                        st.dataframe(
                            flagged_display,
                            use_container_width=True,
                            hide_index=True
                        )

                    else:

                        st.success(
                            "No transactions were flagged by the model."
                        )

                    # ------------------------------------------------
                    # 8. COMPLETE PREDICTION TABLE
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("📋 Complete Prediction Results")

                    st.dataframe(
                        analytics_result,
                        use_container_width=True,
                        hide_index=True
                    )

                    # ------------------------------------------------
                    # 9. DOWNLOADS
                    # ------------------------------------------------

                    st.divider()

                    st.subheader("📥 Download Analytics Reports")

                    st.download_button(
                        "Download Complete Analytics Results",
                        data=analytics_result.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="fraudgraph_analytics_results.csv",
                        mime="text/csv",
                        key="download_analytics_complete"
                    )

                    st.download_button(
                        "Download Flagged Transactions",
                        data=analytics_flagged.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="fraudgraph_flagged_transactions.csv",
                        mime="text/csv",
                        key="download_analytics_flagged"
                    )

                    st.download_button(
                        "Download Transaction Type Analysis",
                        data=type_analysis.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="fraudgraph_type_analysis.csv",
                        mime="text/csv",
                        key="download_analytics_type"
                    )

                    st.download_button(
                        "Download Time Analysis",
                        data=time_analysis.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="fraudgraph_time_analysis.csv",
                        mime="text/csv",
                        key="download_analytics_time"
                    )

                    st.success(
                        "Fraud Pattern Analytics generated successfully."
                    )

                    st.caption(
                        "Model-flagged transactions are risk indicators, "
                        "not confirmed fraud cases."
                    )

        except Exception as analytics_error:

            st.error(
                f"Fraud Analytics failed: {analytics_error}"
            )

# ============================================================
# PHASE 33 — TEMPORAL TRANSACTION GRAPH ANALYSIS
# ============================================================

elif page == "Temporal Analysis":

    st.title("⏱️ Temporal Transaction Analysis")

    st.markdown("""
    Identify rapid transaction sequences and short time-gap transfer chains.
    These patterns are investigative indicators, not proof of fraud or proof
    that the same funds were transferred between accounts.
    """)

    temporal_file = st.file_uploader(
        "Upload transaction CSV for Temporal Analysis",
        type=["csv"],
        key="temporal_analysis_upload"
    )

    if temporal_file is None:
        st.info(
            "Upload a CSV containing nameOrig, nameDest, step, and amount. "
            "For a quick test, use a small sample rather than the full dataset."
        )

    else:
        try:
            temporal_data = pd.read_csv(temporal_file)

            temporal_required = ["nameOrig", "nameDest", "step", "amount"]
            temporal_missing = [
                col for col in temporal_required
                if col not in temporal_data.columns
            ]

            if temporal_missing:
                st.error(
                    "Missing required columns: " + ", ".join(temporal_missing)
                )

            elif temporal_data.empty:
                st.warning("The uploaded CSV contains no transactions.")

            else:
                st.subheader("Dataset Preview")
                st.dataframe(
                    temporal_data.head(10),
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    f"Loaded {len(temporal_data):,} transactions. "
                    "The temporal detectors process the uploaded rows directly."
                )

                temporal_window = st.slider(
                    "Maximum time gap for rapid transfers (steps)",
                    min_value=1,
                    max_value=10,
                    value=3,
                    key="temporal_rapid_window"
                )

                chain_gap = st.slider(
                    "Maximum time gap for transaction chains (steps)",
                    min_value=1,
                    max_value=10,
                    value=3,
                    key="temporal_chain_gap"
                )

                maximum_chains = st.number_input(
                    "Maximum chains to return",
                    min_value=100,
                    max_value=20000,
                    value=10000,
                    step=100,
                    key="temporal_maximum_chains"
                )

                if st.button(
                    "🔎 Run Temporal Analysis",
                    key="run_temporal_analysis"
                ):
                    with st.spinner("Detecting temporal transaction patterns..."):
                        rapid_results = detect_rapid_transfers(
                            temporal_data,
                            time_window=int(temporal_window)
                        )

                        chain_results = detect_transaction_chains(
                            temporal_data,
                            maximum_gap=int(chain_gap),
                            maximum_chains=int(maximum_chains)
                        )

                    rapid_df = pd.DataFrame(rapid_results)
                    chains_df = pd.DataFrame(chain_results)

                    st.divider()
                    st.subheader("Temporal Analysis Results")

                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric("Transactions Analyzed", f"{len(temporal_data):,}")
                    metric2.metric("Rapid Transfers", f"{len(rapid_df):,}")
                    metric3.metric("Transaction Chains", f"{len(chains_df):,}")

                    st.markdown("#### Rapid Transfer Patterns")
                    if not rapid_df.empty:
                        st.dataframe(
                            rapid_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        if "time_gap" in rapid_df.columns:
                            gap_counts = (
                                rapid_df["time_gap"]
                                .value_counts()
                                .sort_index()
                                .rename_axis("Time Gap")
                                .reset_index(name="Pattern Count")
                            )
                            gap_fig = go.Figure(
                                data=[go.Bar(
                                    x=gap_counts["Time Gap"],
                                    y=gap_counts["Pattern Count"]
                                )]
                            )
                            gap_fig.update_layout(
                                title="Rapid Transfer Patterns by Time Gap",
                                xaxis_title="Time Gap (steps)",
                                yaxis_title="Detected Patterns",
                                template="plotly_dark"
                            )
                            st.plotly_chart(gap_fig, use_container_width=True)

                        st.download_button(
                            "Download Rapid Transfer Results",
                            data=rapid_df.to_csv(index=False).encode("utf-8"),
                            file_name="fraudgraph_rapid_transfers.csv",
                            mime="text/csv",
                            key="download_temporal_rapid"
                        )
                    else:
                        st.info("No rapid transfer patterns were detected with the selected time window.")

                    st.markdown("#### Transaction Chains")
                    if not chains_df.empty:
                        st.dataframe(
                            chains_df,
                            use_container_width=True,
                            hide_index=True
                        )
                        st.download_button(
                            "Download Transaction Chain Results",
                            data=chains_df.to_csv(index=False).encode("utf-8"),
                            file_name="fraudgraph_transaction_chains.csv",
                            mime="text/csv",
                            key="download_temporal_chains"
                        )
                    else:
                        st.info("No transaction chains were detected with the selected time gap.")

                    st.warning(
                        "Interpretation: temporal proximity alone does not establish "
                        "fraud, common control, or movement of the same funds. "
                        "Review the underlying transactions and other evidence."
                    )

        except Exception as temporal_error:
            st.error(f"Temporal Analysis failed: {temporal_error}")

st.sidebar.divider()

st.sidebar.caption(
    "FraudGraph AI | Academic ML Investigation Project"
)