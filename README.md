\# FraudGraph AI

\### Graph-Based Financial Fraud Detection \& Intelligent Transaction Investigation



FraudGraph AI is a machine learning-powered financial fraud detection platform that combines \*\*XGBoost, graph analytics, and explainable AI\*\* to identify suspicious transactions, uncover potentially fraudulent account networks, and support intelligent financial investigations.



\### Key Features

\- \*\*Fraud Detection:\*\* XGBoost-based transaction classification.

\- \*\*Graph Intelligence:\*\* Network analysis of sender-receiver relationships.

\- \*\*Fraud Ring Detection:\*\* Identification of suspicious fan-in, fan-out, and cycle patterns.

\- \*\*Temporal Analysis:\*\* Detection of rapid transfers and suspicious transaction chains.

\- \*\*Explainable AI:\*\* SHAP-based feature importance and prediction explanations.

\- \*\*Investigation Dashboard:\*\* Interactive Streamlit analytics, fraud insights, and case report generation.

\- \*\*Case Management:\*\* SQLite-backed investigation record persistence.



\### Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `NetworkX` · `SHAP` · `Plotly` · `Streamlit` · `SQLite`



\### Dataset

\*\*PaySim Synthetic Financial Dataset\*\* — used for transaction analysis and fraud detection model development.



\### Run Locally

```bash

git clone YOUR\_REPOSITORY\_URL

cd FraudGraph



python -m venv .venv



\# Windows

.venv\\Scripts\\activate



pip install -r requirements.txt

streamlit run app/app.py

```



\*Note: Dataset files and trained model artifacts are excluded from this repository. Configure the required data and model files before running the application.\*



\### Project Status

Actively developed as an AI/ML project focused on graph-based financial fraud detection and intelligent transaction investigation.

