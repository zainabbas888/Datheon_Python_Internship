import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")

# 1. Load data
if os.path.exists("housing.csv"):
    df = pd.read_csv("housing.csv")
else:
    from sklearn.datasets import fetch_california_housing
    raw = fetch_california_housing(as_frame=True).frame
    df = raw.rename(columns={
        "MedInc": "median_income", "HouseAge": "housing_median_age",
        "AveRooms": "ave_rooms", "AveBedrms": "ave_bedrms",
        "Population": "population", "AveOccup": "ave_occup",
        "Latitude": "latitude", "Longitude": "longitude",
        "MedHouseVal": "median_house_value"})
    df["median_house_value"] *= 100000
    df["households"] = (df["population"] / df["ave_occup"]).round()
    df["total_rooms"] = (df["ave_rooms"] * df["households"]).round()
    df["total_bedrooms"] = (df["ave_bedrms"] * df["households"]).round()
    df = df.drop(columns=["ave_rooms", "ave_bedrms", "ave_occup"])

print(df.shape)
print(df.head())
print(df.isna().sum())

# 2. Feature engineering (ratios and interactions)
df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
df["population_per_household"] = df["population"] / df["households"]
df["income_x_rooms"] = df["median_income"] * df["rooms_per_household"]
df["income_x_age"] = df["median_income"] * df["housing_median_age"]

# 3. Correlation heatmap and VIF (multicollinearity)
num_df = df.select_dtypes(include=np.number)
plt.figure(figsize=(11, 8))
sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.show()

def vif_table(frame):
    X = frame.fillna(frame.median())
    out = {}
    for col in X.columns:
        others = X.drop(columns=col)
        r2 = LinearRegression().fit(others, X[col]).score(others, X[col])
        out[col] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(out).sort_values(ascending=False).rename("VIF")

print(vif_table(num_df.drop(columns="median_house_value")))
print("VIF above ~10 means strong multicollinearity.")

# 4. Split, impute, scale, encode (all inside a pipeline, so no leakage)
target = "median_house_value"
X = df.drop(columns=target)
y = df[target]
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
num_cols = X.select_dtypes(include=np.number).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE)

transformers = [("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                  ("scaler", StandardScaler())]), num_cols)]
if cat_cols:
    transformers.append(("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))]), cat_cols))
preprocess = ColumnTransformer(transformers)

# 5. Train OLS, Ridge, Lasso (GridSearchCV over alpha)
ols = Pipeline([("prep", preprocess), ("model", LinearRegression())]).fit(X_train, y_train)

ridge_grid = GridSearchCV(
    Pipeline([("prep", preprocess), ("model", Ridge())]),
    {"model__alpha": np.logspace(-3, 3, 13)},
    cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_train, y_train)

lasso_grid = GridSearchCV(
    Pipeline([("prep", preprocess), ("model", Lasso(max_iter=20000))]),
    {"model__alpha": np.logspace(-2, 3, 11)},
    cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_train, y_train)

print("Best Ridge alpha:", ridge_grid.best_params_["model__alpha"])
print("Best Lasso alpha:", lasso_grid.best_params_["model__alpha"])

models = {"OLS": ols, "Ridge (L2)": ridge_grid.best_estimator_,
          "Lasso (L1)": lasso_grid.best_estimator_}

# 6. Compare RMSE, MAE, R²
rows, preds = [], {}
for name, m in models.items():
    p = m.predict(X_test)
    preds[name] = p
    rows.append({"Model": name,
                 "RMSE": np.sqrt(mean_squared_error(y_test, p)),
                 "MAE": mean_absolute_error(y_test, p),
                 "R²": r2_score(y_test, p)})
results = pd.DataFrame(rows).set_index("Model").round(4)
print(results)

# 7. Predicted vs actual
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
lims = [y_test.min(), y_test.max()]
for ax, (name, p) in zip(axes, preds.items()):
    ax.scatter(y_test, p, alpha=0.3, s=10)
    ax.plot(lims, lims, "r--", label="Perfect fit")
    ax.set_title(f"{name}  (R²={r2_score(y_test, p):.3f})")
    ax.set_xlabel("Actual value")
axes[0].set_ylabel("Predicted value")
axes[0].legend()
plt.tight_layout()
plt.show()

# 8. Residual distributions
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharex=True)
for ax, (name, p) in zip(axes, preds.items()):
    resid = y_test - p
    sns.histplot(resid, kde=True, bins=50, ax=ax)
    ax.axvline(0, color="r", linestyle="--")
    ax.set_title(f"{name} residuals (mean={resid.mean():.0f})")
    ax.set_xlabel("Residual (actual - predicted)")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharex=True, sharey=True)
for ax, (name, p) in zip(axes, preds.items()):
    ax.scatter(p, y_test - p, alpha=0.3, s=10)
    ax.axhline(0, color="r", linestyle="--")
    ax.set_title(f"{name}: residuals vs predicted")
    ax.set_xlabel("Predicted value")
axes[0].set_ylabel("Residual")
plt.tight_layout()
plt.show()

# 9. Coefficients: how Ridge and Lasso treat correlated features
feat_names = models["OLS"].named_steps["prep"].get_feature_names_out()
coefs = pd.DataFrame({n: m.named_steps["model"].coef_ for n, m in models.items()},
                     index=feat_names)
coefs.plot(kind="barh", figsize=(10, 9))
plt.title("Coefficients (standardized features)")
plt.tight_layout()
plt.show()
print("Features Lasso set to zero:", list(coefs.index[coefs["Lasso (L1)"] == 0]))