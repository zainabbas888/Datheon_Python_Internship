import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if you want plots to pop up
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

RANDOM_STATE = 42
OUT = "outputs"
DATA_CSV = os.path.join("data", "iris.csv")
os.makedirs(OUT, exist_ok=True)
os.makedirs("data", exist_ok=True)

# 1. Load data
if os.path.exists(DATA_CSV):
    df = pd.read_csv(DATA_CSV)
else:
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df = df.drop(columns="target")
    df.to_csv(DATA_CSV, index=False)

print("Shape:", df.shape)
print(df.head(), "\n")
print(df.describe().round(2), "\n")
print("Missing values:\n", df.isna().sum(), "\n")
print("Class balance:\n", df["species"].value_counts(), "\n")

feature_names = [c for c in df.columns if c != "species"]
class_names = sorted(df["species"].unique())
X = df[feature_names]
y = df["species"].map({c: i for i, c in enumerate(class_names)})

# 2. EDA
sns.pairplot(df, hue="species", diag_kind="kde", palette="Set1")
plt.suptitle("Iris Pairplot", y=1.02)
plt.savefig(f"{OUT}/01_pairplot.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 5))
sns.heatmap(X.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation")
plt.savefig(f"{OUT}/02_correlation.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Split (80/20) + scale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)  # fit on train only
X_test_s = scaler.transform(X_test)

# 4. Train and evaluate
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
}
results, preds = [], {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    p = model.predict(X_test_s)
    preds[name] = p
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, p),
        "Precision": precision_score(y_test, p, average="macro", zero_division=0),
        "Recall": recall_score(y_test, p, average="macro", zero_division=0),
        "F1-score": f1_score(y_test, p, average="macro", zero_division=0),
    })
    print(f"=== {name} ===")
    print(classification_report(y_test, p, target_names=class_names, zero_division=0))

res_df = pd.DataFrame(results).set_index("Model").round(4)
print("Benchmark (macro-averaged):\n", res_df, "\n")
res_df.to_csv(f"{OUT}/metrics.csv")

ax = res_df.plot(kind="bar", figsize=(8, 5), ylim=(0, 1.05), rot=0)
ax.set_title("Model Benchmark")
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUT}/03_metrics_comparison.png", dpi=150)
plt.close()

# 5. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, p) in zip(axes, preds.items()):
    cm = confusion_matrix(y_test, p)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_title(f"{name}\nConfusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{OUT}/04_confusion_matrices.png", dpi=150)
plt.close()

# 6. Decision boundaries (2 petal features, for visualization only)
f_idx = [feature_names.index("petal length (cm)"),
         feature_names.index("petal width (cm)")]
sc2 = StandardScaler()
X2_train = sc2.fit_transform(X_train.iloc[:, f_idx])
X2_test = sc2.transform(X_test.iloc[:, f_idx])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
cmap_bg = matplotlib.colors.ListedColormap(["#ffd6d6", "#d6e4ff", "#d6ffd9"])
cmap_pt = matplotlib.colors.ListedColormap(["#d62728", "#1f77b4", "#2ca02c"])
x_min, x_max = X2_train[:, 0].min() - 1, X2_train[:, 0].max() + 1
y_min, y_max = X2_train[:, 1].min() - 1, X2_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400),
                     np.linspace(y_min, y_max, 400))
grid = np.c_[xx.ravel(), yy.ravel()]

for ax, (name, base) in zip(axes, models.items()):
    m = type(base)(**base.get_params()).fit(X2_train, y_train)
    Z = m.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, cmap=cmap_bg, alpha=0.9)
    ax.scatter(X2_train[:, 0], X2_train[:, 1], c=y_train, cmap=cmap_pt,
               edgecolor="k", s=40, label="train")
    ax.scatter(X2_test[:, 0], X2_test[:, 1], c=y_test, cmap=cmap_pt,
               edgecolor="k", marker="*", s=160, label="test")
    acc = accuracy_score(y_test, m.predict(X2_test))
    ax.set_title(f"{name} (2 features, test acc={acc:.2f})")
    ax.set_xlabel("petal length (scaled)")
    ax.set_ylabel("petal width (scaled)")
    ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig(f"{OUT}/05_decision_boundaries.png", dpi=150)
plt.close()

print(f"Done. Plots and metrics saved in ./{OUT}/")