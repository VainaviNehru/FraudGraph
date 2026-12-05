import shap
import pandas as pd
import matplotlib.pyplot as plt

def create_shap_explainer(model):
    """
    Creates a SHAP TreeExplainer for the FraudGraph XGBoost model.
    """
    explainer = shap.TreeExplainer(model)
    return explainer


def explain_transaction(explainer, transaction_data):
    """
    Generates SHAP values for a single transaction.
    """
    shap_values = explainer.shap_values(transaction_data)
    return shap_values


def get_global_importance(explainer, sample_data):
    """
    Calculates mean absolute SHAP values for global feature importance.
    """
    shap_values = explainer.shap_values(sample_data)

    importance = pd.DataFrame({
        "Feature": sample_data.columns,
        "Importance": abs(shap_values).mean(axis=0)
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    return importance