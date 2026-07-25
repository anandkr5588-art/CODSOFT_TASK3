# CODSOFT_TASK3 — Customer Churn Prediction

## 📌 Task
Develop a machine learning model to predict customer churn for a subscription/bank-based business, using historical customer data such as usage behavior and demographics.

## 📂 Dataset
**Churn Modelling Dataset (Kaggle):**
🔗 https://www.kaggle.com/datasets/aakash50897/churn-modellingcsv

- 10,000 bank customer records (`Churn_Modelling.csv`)
- Features used: `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`
- Target column: `Exited` (1 = customer churned, 0 = customer stayed)
- Identifier columns (`RowNumber`, `CustomerId`, `Surname`) dropped before modeling
- Class distribution: 7,963 stayed vs 2,037 churned (~20.4% churn rate — see `Figure_10.png`)

## 🛠️ Approach
1. **EDA:** Checked churn distribution, feature histograms (`Age`, `Balance`, `EstimatedSalary` — `Figure_11/12/13.png`) and correlation heatmap (`Figure_14.png`)
2. **Cleaning:** Dropped non-predictive ID columns
3. **Encoding:** Label-encoded `Geography` and `Gender`
4. **Split:** 75/25 train-test split, stratified on `Exited`
5. **Scaling:** `StandardScaler` applied for Logistic Regression
6. **Models trained:** Logistic Regression, Random Forest, Gradient Boosting
7. **Evaluation:** Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrix, ROC curve — per model
8. **Feature importance:** Extracted from Random Forest
9. **Model persisted:** Best model + scaler saved as `customer_churn_model.pkl` and `scaler.pkl`

## 📊 Results (on held-out test set, 2,500 customers)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 81.0% | 0.63 | 0.16 | 0.25 | 0.78 |
| Random Forest | 87.0% | **0.85** | 0.44 | 0.58 | **0.87** |
| Gradient Boosting | **87.2%** | 0.79 | **0.51** | **0.62** | **0.87** |

**Confusion Matrices:**
- Logistic Regression — `Figure_15.png` (only 80 of 509 actual churners caught — very high false-negative rate)
- Random Forest — `Figure_1.png` (226 of 509 churners caught, very few false positives — 41)
- Gradient Boosting — `Figure_3.png` (258 of 509 churners caught — best recall of the three)

**ROC Curves:** `Figure_16.png` (Logistic Regression, AUC 0.78), `Figure_2.png` (Random Forest, AUC 0.87), `Figure_4.png` (Gradient Boosting, AUC 0.87)

**Metric Comparison Charts:** `Figure_6.png` (Accuracy), `Figure_7.png` (Precision), `Figure_8.png` (Recall), `Figure_9.png` (F1-score)

## 🔑 Feature Importance (Random Forest — `Figure_5.png`)
1. **Age** — strongest predictor by far
2. **NumOfProducts**
3. **Balance**
4. **IsActiveMember**
5. **EstimatedSalary**
6. **CreditScore**
7. Geography, Tenure, Gender, HasCrCard — comparatively minor influence

This aligns with the correlation heatmap (`Figure_14.png`), where `Age` (+0.29), `IsActiveMember` (−0.16), and `Balance` (+0.12) show the strongest relationships with `Churn`.

## 🔑 Key Takeaway
Logistic Regression misses most churners (only 16% recall) despite decent accuracy — accuracy alone hides poor churn-catching ability. **Gradient Boosting gives the best recall/F1 balance**, making it the most useful model for a retention team that wants to flag likely churners early, while Random Forest offers the highest precision if minimizing false alarms matters more.

## 📁 Files in this repo
- `customer_churn_prediction_complete.py` — full training & evaluation script
- `customer_churn_model.pkl` — saved best model
- `scaler.pkl` — saved `StandardScaler` (needed for Logistic Regression inference)
- `Figure_1.png` to `Figure_16.png` — confusion matrices, ROC curves, feature importance, EDA plots, metric comparisons

## 🚀 How to Run
```bash
pip install -r requirements.txt
```
1. Download `Churn_Modelling.csv` from the Kaggle link above and place it in this folder
2. In `customer_churn_prediction_complete.py`, replace the `load_data()` function with:
   ```python
   df = pd.read_csv("Churn_Modelling.csv")
   df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
   df = df.rename(columns={"Exited": "Churn"})
   ```
3. Run:
   ```bash
   python3 customer_churn_prediction_complete.py
   ```

## 🧰 Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib

## 🏷️ Internship
This project was completed as **Task 3** of the CodSoft Machine Learning Internship.

#codsoft #internship #machinelearning
