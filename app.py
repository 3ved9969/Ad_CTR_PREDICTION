import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Ad CTR Prediction", layout="wide")

# -----------------------------
# Load model and scaler
# -----------------------------
model = joblib.load("ctr_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# Load dataset and recreate notebook preprocessing
# -----------------------------
df = pd.read_csv("advertising.csv")
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df["Hour"] = df["Timestamp"].dt.hour
df["Day"] = df["Timestamp"].dt.day
df["Month"] = df["Timestamp"].dt.month

df.drop(["Ad Topic Line", "City", "Country", "Timestamp"], axis=1, inplace=True)

X = df.drop("Clicked on Ad", axis=1)
y = df["Clicked on Ad"]

# same split logic as notebook
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# -----------------------------
# Title
# -----------------------------
st.title("Ad Click Through Rate Prediction System")
st.write("Predict click probability, rank ads, and visualize notebook-generated model outputs.")

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2 = st.tabs(["Live Prediction", "Notebook Visualizations"])

# =========================================================
# TAB 1: LIVE PREDICTION
# =========================================================
with tab1:
    st.subheader("Enter User Details")

    col1, col2 = st.columns(2)

    with col1:
        time_spent = st.slider("Daily Time Spent on Site", 0, 100, 50)
        age = st.slider("Age", 18, 70, 30)
        income = st.number_input("Area Income", 20000, 100000, 50000)

    with col2:
        internet_usage = st.slider("Daily Internet Usage", 50, 300, 150)
        male = st.selectbox("Gender (0 = Female, 1 = Male)", [0, 1])
        hour = st.slider("Hour", 0, 23, 12)
        day = st.slider("Day", 1, 31, 15)
        month = st.slider("Month", 1, 12, 6)

    if st.button("Predict CTR"):
        input_data = pd.DataFrame([{
            "Daily Time Spent on Site": time_spent,
            "Age": age,
            "Area Income": income,
            "Daily Internet Usage": internet_usage,
            "Male": male,
            "Hour": hour,
            "Day": day,
            "Month": month
        }])

        input_scaled = scaler.transform(input_data)
        prob = model.predict_proba(input_scaled)[0][1]

        st.subheader("Prediction Result")
        st.metric("Predicted Click Probability", f"{prob:.4f}")

        # Probability chart
        fig1, ax1 = plt.subplots(figsize=(4,2))
        ax1.bar(["No Click", "Click"], [1 - prob, prob])
        ax1.set_ylabel("Probability")
        ax1.set_title("Predicted Click vs No Click Probability")
        st.pyplot(fig1)

        # Ad ranking
        ads = pd.DataFrame({
            "Ad": ["Ad_A", "Ad_B", "Ad_C"],
            "Bid": [5, 4, 6]
        })
        ads["Predicted_CTR"] = prob
        ads["AdRank"] = ads["Bid"] * ads["Predicted_CTR"]
        ads = ads.sort_values(by="AdRank", ascending=False)

        st.subheader("Ad Ranking")
        st.dataframe(ads, use_container_width=True)

        fig2, ax2 = plt.subplots(figsize=(4,2))
        ax2.bar(ads["Ad"], ads["AdRank"])
        ax2.set_ylabel("AdRank Score")
        ax2.set_title("Ads Ranked by Bid × Predicted CTR")
        st.pyplot(fig2)

        # -----------------------------
        # Sensitivity graph
        # This helps you SEE whether Hour/Day/Month matter
        # -----------------------------
        st.subheader("Feature Sensitivity Analysis")

        feature_to_vary = st.selectbox(
            "Choose feature to visualize effect on probability",
            ["Hour", "Day", "Month", "Age", "Daily Internet Usage", "Daily Time Spent on Site"]
        )

        temp_df = pd.DataFrame([{
            "Daily Time Spent on Site": time_spent,
            "Age": age,
            "Area Income": income,
            "Daily Internet Usage": internet_usage,
            "Male": male,
            "Hour": hour,
            "Day": day,
            "Month": month
        }])

        if feature_to_vary == "Hour":
            values = list(range(0, 24))
        elif feature_to_vary == "Day":
            values = list(range(1, 32))
        elif feature_to_vary == "Month":
            values = list(range(1, 13))
        elif feature_to_vary == "Age":
            values = list(range(18, 71))
        elif feature_to_vary == "Daily Internet Usage":
            values = list(range(50, 301, 10))
        else:
            values = list(range(0, 101, 5))

        probs = []
        for v in values:
            temp_df[feature_to_vary] = v
            temp_scaled = scaler.transform(temp_df)
            p = model.predict_proba(temp_scaled)[0][1]
            probs.append(p)

        fig_sense, ax_sense = plt.subplots(figsize=(4,2))
        ax_sense.plot(values, probs, marker="o")
        ax_sense.set_xlabel(feature_to_vary)
        ax_sense.set_ylabel("Predicted Click Probability")
        ax_sense.set_title(f"Effect of {feature_to_vary} on Click Probability")
        st.pyplot(fig_sense)

# =========================================================
# TAB 2: NOTEBOOK VISUALIZATIONS
# =========================================================
with tab2:
    st.subheader("Notebook Evaluation Visualizations")

    col3, col4 = st.columns(2)
    with col3:
        st.metric("Accuracy", f"{(y_pred == y_test).mean():.4f}")
    with col4:
        st.metric("ROC-AUC", f"{roc_auc_score(y_test, y_prob):.4f}")

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    fig_cm, ax_cm = plt.subplots(figsize=(4,2))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax_cm)
    st.pyplot(fig_cm)

    # ROC Curve
    st.subheader("ROC Curve")
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig_roc, ax_roc = plt.subplots(figsize=(4,2))
    ax_roc.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.4f}")
    ax_roc.plot([0, 1], [0, 1], "--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend()
    st.pyplot(fig_roc)

    # Feature Importance
    st.subheader("Feature Importance")
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        importance_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": importance
        }).sort_values(by="Importance", ascending=False)

        st.dataframe(importance_df, use_container_width=True)

        fig_imp, ax_imp = plt.subplots(figsize=(4,2))
        ax_imp.barh(importance_df["Feature"], importance_df["Importance"])
        ax_imp.set_xlabel("Importance")
        ax_imp.set_title("Model Feature Importance")
        ax_imp.invert_yaxis()
        st.pyplot(fig_imp)

    # Target distribution
    st.subheader("Clicked vs Not Clicked Distribution")
    fig_dist, ax_dist = plt.subplots()
    df["Clicked on Ad"].value_counts().plot(kind="bar", ax=ax_dist)
    ax_dist.set_xlabel("Clicked on Ad")
    ax_dist.set_ylabel("Count")
    ax_dist.set_title("Click Distribution")
    st.pyplot(fig_dist)