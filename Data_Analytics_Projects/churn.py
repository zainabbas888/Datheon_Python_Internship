import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")

# 1. Load data and clean TotalCharges
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(df.shape)
print(df.head())

# TotalCharges is text because some rows contain a blank space
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
null_rows = df[df["TotalCharges"].isna()]
print("Null TotalCharges rows:", len(null_rows))
print("Their tenure values:", null_rows["tenure"].unique())

# Those customers have tenure 0 (new, never billed), so 0 is the correct value
df["TotalCharges"] = df["TotalCharges"].fillna(0)

df = df.drop(columns="customerID")
df["Churn"] = (df["Churn"] == "Yes").astype(int)
print(df.isna().sum().sum(), "nulls remaining")

# 2. Class balance
counts = df["Churn"].value_counts()
print(counts)
print(f"Churn rate: {counts[1] / len(df):.1%}")
sns.countplot(x="Churn", data=df)
plt.title("Churn class distribution (0 = stayed, 1 = churned)")
plt.show()

# 3. Split and encode (OneHotEncoder)
X = df.drop(columns="Churn")
y = df["Churn"]
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
num_cols = X.select_dtypes(include=np.number).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

def make_prep():
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
        remainder="passthrough", verbose_feature_names_out=False)

# 4. Build models
# Random Forest uses SMOTE (inside the pipeline, so only training folds are resampled)
# XGBoost uses scale_pos_weight (negatives / positives)
spw = (y_train == 0).sum() / (y_train == 1).sum()
print("scale_pos_weight:", round(spw, 2))

rf_pipe = ImbPipeline([
    ("prep", make_prep()),
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("model", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=3,
                                     random_state=RANDOM_STATE, n_jobs=-1)),
])

xgb_pipe = ImbPipeline([
    ("prep", make_prep()),
    ("model", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=spw, eval_metric="logloss",
                            random_state=RANDOM_STATE, n_jobs=-1)),
])
models = {"Random Forest (SMOTE)": rf_pipe, "XGBoost (scale_pos_weight)": xgb_pipe}

# 5. Stratified 5-fold cross-validation (ROC-AUC)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
for name, pipe in models.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    print(f"{name}: CV ROC-AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")

# 6. Fit on full training set, evaluate on test set
probs, preds = {}, {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    probs[name] = pipe.predict_proba(X_test)[:, 1]
    preds[name] = pipe.predict(X_test)
    auc = roc_auc_score(y_test, probs[name])
    print(f"\n=== {name} ===")
    print(f"Test ROC-AUC: {auc:.4f}  ->  {'PASS (> 0.80)' if auc > 0.80 else 'below 0.80'}")
    print(classification_report(y_test, preds[name], target_names=["Stayed", "Churned"]))

# 7. ROC curves
plt.figure(figsize=(7, 6))
for name, p in probs.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_test, p):.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves: Customer Churn")
plt.legend(loc="lower right")
plt.show()

# 8. Confusion matrices (threshold 0.5)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, p) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, p),
                           display_labels=["Stayed", "Churned"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.show()

# 9. Top 10 feature importances
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, (name, pipe) in zip(axes, models.items()):
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
    top10 = imp.sort_values(ascending=False).head(10)[::-1]
    top10.plot(kind="barh", ax=ax, color="teal")
    ax.set_title(f"Top 10 features: {name}")
    ax.set_xlabel("Importance")
    print(f"\n{name}\n", top10[::-1].round(4))
plt.tight_layout()
plt.show()