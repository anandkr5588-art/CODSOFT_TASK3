"""
CODSOFT - Machine Learning Internship
TASK 3: CUSTOMER CHURN PREDICTION
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# -------------------------------------------------------
# Generate Synthetic Dataset
# -------------------------------------------------------
def load_data(n_samples=2000):

    tenure = np.random.randint(0, 72, n_samples)
    monthly_charges = np.random.normal(70, 30, n_samples).clip(20, 150)
    usage_score = np.random.uniform(0, 100, n_samples)
    age = np.random.randint(18, 75, n_samples)
    support_calls = np.random.poisson(1.5, n_samples)

    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        n_samples,
        p=[0.55, 0.25, 0.20],
    )

    gender = np.random.choice(["Male", "Female"], n_samples)

    churn_prob = (
        0.5
        - 0.006 * tenure
        + 0.003 * monthly_charges
        - 0.004 * usage_score
        + 0.05 * support_calls
        + np.where(contract == "Month-to-month", 0.15, -0.10)
    )

    churn_prob = np.clip(churn_prob, 0.02, 0.95)

    churn = np.random.binomial(1, churn_prob)

    df = pd.DataFrame(
        {
            "Age": age,
            "Gender": gender,
            "Tenure": tenure,
            "MonthlyCharges": monthly_charges.round(2),
            "UsageScore": usage_score.round(2),
            "SupportCalls": support_calls,
            "ContractType": contract,
            "Churn": churn,
        }
    )

    return df


# -------------------------------------------------------
# Main Function
# -------------------------------------------------------
def main():

    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 60)

    df = load_data()

    print("\nDataset Shape:", df.shape)
    print("Churn Rate: {:.2f}%".format(df["Churn"].mean() * 100))

    # Encode categorical columns
    df_encoded = df.copy()

    for col in ["Gender", "ContractType"]:
        encoder = LabelEncoder()
        df_encoded[col] = encoder.fit_transform(df_encoded[col])

    X = df_encoded.drop("Churn", axis=1)
    y = df_encoded["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            random_state=RANDOM_STATE,
        ),
    }

    results = []

    # -------------------------------------------------------
    # Train Models
    # -------------------------------------------------------

    for model_name, model in models.items():

        if model_name == "Logistic Regression":

            model.fit(X_train_scaled, y_train)

            preds = model.predict(X_test_scaled)

            probs = model.predict_proba(X_test_scaled)[:, 1]

        else:

            model.fit(X_train, y_train)

            preds = model.predict(X_test)

            probs = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, preds)
        precision = precision_score(y_test, preds, zero_division=0)
        recall = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        roc = roc_auc_score(y_test, probs)

        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "ROC-AUC": roc,
            }
        )

        print("\n" + "=" * 60)
        print(model_name)
        print("=" * 60)

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC-AUC  : {roc:.4f}")

        print("\nConfusion Matrix")
        print(confusion_matrix(y_test, preds))

        print("\nClassification Report")

        print(
            classification_report(
                y_test,
                preds,
                target_names=["Stayed", "Churned"],
                zero_division=0,
            )
        )

        # ----------------------------
        # Confusion Matrix Plot
        # ----------------------------

        plt.figure(figsize=(5, 4))

        sns.heatmap(
            confusion_matrix(y_test, preds),
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Stayed", "Churned"],
            yticklabels=["Stayed", "Churned"],
        )

        plt.title(f"Confusion Matrix - {model_name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.show()

        # ----------------------------
        # ROC Curve
        # ----------------------------

        RocCurveDisplay.from_predictions(y_test, probs)

        plt.title(f"ROC Curve - {model_name}")

        plt.tight_layout()

        plt.show()

    # -------------------------------------------------------
    # Feature Importance
    # -------------------------------------------------------

    rf = models["Random Forest"]

    importance = pd.DataFrame(
        {
            "Feature": X.columns,
            "Importance": rf.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    print("\n")
    print("=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)

    print(importance)

    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
    )

    plt.title("Random Forest Feature Importance")

    plt.tight_layout()

    plt.show()

    # -------------------------------------------------------
    # Model Comparison
    # -------------------------------------------------------

    results_df = pd.DataFrame(results)

    print("\n")
    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(results_df)

    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=results_df,
        x="Model",
        y="Accuracy",
    )

    plt.title("Accuracy Comparison")

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.show()


# -------------------------------------------------------
# Run Program
# -------------------------------------------------------

if __name__ == "__main__":
    main()