
import streamlit as st
import pandas as pd
import networkx as nx
from datetime import datetime
import uuid

st.set_page_config(
    page_title="FraudGraph Case Report Generator",
    page_icon="📄",
    layout="wide"
)

st.title("📄 FraudGraph — Cluster Investigation Case Report")
st.caption("Graph-based transaction investigation and case report generation")

st.warning("Standalone prototype. The main FraudGraph app is not modified.")

uploaded_file = st.file_uploader(
    "Upload cluster transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        required_columns = [
            "nameOrig", "nameDest", "step", "type", "amount"
        ]

        missing_columns = [
            col for col in required_columns if col not in df.columns
        ]

        if missing_columns:
            st.error("Missing columns: " + ", ".join(missing_columns))
        else:
            df = df.copy()
            st.success("CSV uploaded successfully!")

            # Graph construction
            graph = nx.DiGraph()

            for _, row in df.iterrows():
                graph.add_edge(
                    str(row["nameOrig"]),
                    str(row["nameDest"])
                )

            unique_accounts = graph.number_of_nodes()

            # Cycle detection
            cycles = list(nx.simple_cycles(graph))
            cycle_accounts = set()
            cycle_edges = set()

            for cycle in cycles:
                cycle_accounts.update(cycle)

                for i in range(len(cycle)):
                    source = cycle[i]
                    target = cycle[(i + 1) % len(cycle)]
                    cycle_edges.add((source, target))

            # Funnel detection
            receiver_profiles = (
                df.groupby("nameDest")
                .agg(
                    unique_senders=("nameOrig", "nunique"),
                    transaction_count=("nameOrig", "count"),
                    total_received=("amount", "sum")
                )
                .reset_index()
            )

            funnel_profiles = receiver_profiles[
                receiver_profiles["unique_senders"] >= 3
            ].copy()

            funnel_accounts = (
                funnel_profiles["nameDest"].astype(str).tolist()
            )

            # Evidence tagging
            df["Cycle Evidence"] = df.apply(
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

            df["Funnel Evidence"] = df["nameDest"].apply(
                lambda x: "Yes" if str(x) in funnel_accounts else "No"
            )

            df["Investigation Pattern"] = df.apply(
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

            # Case details
            cluster_id = st.text_input(
                "Cluster ID", value="CLUSTER-001"
            )

            analyst_name = st.text_input(
                "Analyst / Investigator Name"
            )

            case_status = st.selectbox(
                "Case Status",
                ["Open", "Under Investigation", "Escalated", "Closed"]
            )

            analyst_notes = st.text_area(
                "Analyst Notes",
                placeholder="Enter investigation observations..."
            )

            # Summary calculations
            total_amount = float(df["amount"].sum())

            fraud_count = 0
            flagged_amount = 0.0

            for flag_column in ["isFraud", "prediction", "fraud_prediction"]:
                if flag_column in df.columns:
                    fraud_count = int(
                        pd.to_numeric(
                            df[flag_column], errors="coerce"
                        ).fillna(0).sum()
                    )

                    flagged_amount = float(
                        df.loc[
                            pd.to_numeric(
                                df[flag_column], errors="coerce"
                            ).fillna(0) == 1,
                            "amount"
                        ].sum()
                    )
                    break

            mean_probability = None

            for probability_column in [
                "fraud_probability", "probability"
            ]:
                if probability_column in df.columns:
                    mean_probability = float(
                        pd.to_numeric(
                            df[probability_column], errors="coerce"
                        ).mean()
                    )
                    break

            cycle_transaction_count = int(
                (df["Cycle Evidence"] == "Yes").sum()
            )

            funnel_transaction_count = int(
                (df["Funnel Evidence"] == "Yes").sum()
            )

            generated_at = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            case_reference = (
                "FG-"
                + datetime.now().strftime("%Y%m%d")
                + "-"
                + uuid.uuid4().hex[:6].upper()
            )

            # Summary
            st.divider()
            st.subheader("📊 Cluster Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Transactions", len(df))
            col2.metric("Unique Accounts", unique_accounts)
            col3.metric("Total Amount", f"₹{total_amount:,.2f}")
            col4.metric("Model-Flagged", fraud_count)

            col5, col6, col7 = st.columns(3)

            col5.metric("Flagged Amount", f"₹{flagged_amount:,.2f}")
            col6.metric("Detected Cycles", len(cycles))
            col7.metric("Funnel Candidates", len(funnel_accounts))

            st.metric(
                "Transactions in Cycles",
                cycle_transaction_count
            )

            st.metric(
                "Transactions Received by Funnel Accounts",
                funnel_transaction_count
            )

            if mean_probability is not None:
                st.metric(
                    "Mean Fraud Probability",
                    f"{mean_probability:.4f}"
                )

            # Cycle details
            st.divider()
            st.subheader("🔄 Cycle Analysis")

            if cycles:
                cycle_rows = []

                for index, cycle in enumerate(cycles, start=1):
                    cycle_rows.append({
                        "Cycle ID": index,
                        "Cycle Path": " → ".join(cycle + [cycle[0]]),
                        "Accounts": len(cycle)
                    })

                st.dataframe(
                    pd.DataFrame(cycle_rows),
                    use_container_width=True
                )
            else:
                st.info("No directed cycles detected.")

            # Funnel details
            st.divider()
            st.subheader("🎯 Funnel Analysis")

            if not funnel_profiles.empty:
                st.dataframe(
                    funnel_profiles.sort_values(
                        "unique_senders", ascending=False
                    ),
                    use_container_width=True
                )
            else:
                st.info("No funnel candidates detected.")

            # Evidence table
            st.divider()
            st.subheader("🔎 Pattern-Tagged Transaction Evidence")

            st.dataframe(
                df,
                use_container_width=True
            )

            pattern_transactions = df[
                df["Investigation Pattern"]
                != "No identified structural pattern"
            ]

            st.subheader("Transactions Associated with Patterns")

            st.dataframe(
                pattern_transactions,
                use_container_width=True
            )

            # Report generation
            st.divider()

            if st.button("📄 Generate Case Report"):

                report = f"""
============================================================
FRAUDGRAPH — CLUSTER INVESTIGATION CASE REPORT
============================================================

CASE INFORMATION
------------------------------------------------------------
Case Reference: {case_reference}
Generated Date: {generated_at}
Analyst: {analyst_name or "Not specified"}
Case Status: {case_status}
Cluster ID: {cluster_id}

CLUSTER OVERVIEW
------------------------------------------------------------
Total Transactions: {len(df)}
Unique Accounts: {unique_accounts}
Total Transaction Amount: ₹{total_amount:,.2f}
Model-Flagged Transactions: {fraud_count}
Flagged Transaction Amount: ₹{flagged_amount:,.2f}
Transactions in Detected Cycles: {cycle_transaction_count}
Transactions Received by Funnel Accounts: {funnel_transaction_count}
Detected Cycles: {len(cycles)}
Funnel Candidates: {len(funnel_accounts)}
"""

                if mean_probability is not None:
                    report += (
                        "Mean Fraud Probability: "
                        f"{mean_probability:.4f}\n"
                    )

                report += f"""
CYCLE ANALYSIS
------------------------------------------------------------
Detected Cycles: {len(cycles)}
Accounts Participating in Cycles: {len(cycle_accounts)}
"""

                for index, cycle in enumerate(cycles, start=1):
                    report += (
                        f"\nCycle {index}: "
                        + " -> ".join(cycle + [cycle[0]])
                        + "\n"
                    )

                report += f"""
FUNNEL ANALYSIS
------------------------------------------------------------
Funnel Candidates: {len(funnel_accounts)}
Rule: At least 3 unique senders per receiver
"""

                for _, row in funnel_profiles.iterrows():
                    report += (
                        f"\nAccount: {row['nameDest']}\n"
                        f"Unique Senders: {row['unique_senders']}\n"
                        f"Transactions Received: {row['transaction_count']}\n"
                        f"Total Received: ₹{row['total_received']:,.2f}\n"
                    )

                report += f"""
ANALYST NOTES
------------------------------------------------------------
{analyst_notes or "No analyst notes provided."}

PATTERN-ASSOCIATED TRANSACTIONS
------------------------------------------------------------
"""

                report += pattern_transactions.to_string(index=False)

                report += """

------------------------------------------------------------
ALL TRANSACTION EVIDENCE
------------------------------------------------------------
"""

                report += df.to_string(index=False)

                report += """

------------------------------------------------------------
INVESTIGATION LIMITATIONS
------------------------------------------------------------
Cycle and funnel detection are structural heuristics.

Cycle detection operates on a directed graph. Parallel
transactions between the same account pair are represented
as one edge during cycle detection.

The funnel rule identifies receivers with at least
3 distinct senders.

Pattern-tagged transactions are investigative indicators,
not confirmed fraudulent transactions.

Model predictions, cycles, funnels and account connections
do not prove criminal activity.

Independent verification and further investigation
are required.

============================================================
END OF CASE REPORT
============================================================
"""

                st.session_state["case_report"] = report
                st.session_state["case_reference"] = case_reference

                st.success("Case report generated successfully!")

            # Preview and download
            if "case_report" in st.session_state:

                st.subheader("📄 Generated Report Preview")

                st.text_area(
                    "Report Preview",
                    st.session_state["case_report"],
                    height=450
                )

                st.download_button(
                    label="⬇️ Download Case Report (.txt)",
                    data=st.session_state["case_report"],
                    file_name=(
                        st.session_state["case_reference"]
                        + "_case_report.txt"
                    ),
                    mime="text/plain"
                )

    except Exception as e:
        st.error(f"Error processing file: {e}")
