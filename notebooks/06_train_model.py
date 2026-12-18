# Databricks notebook source
# MAGIC %md
# MAGIC # 06 Train: will this school be high-risk next year?
# MAGIC Train on 2016-17..2022-23, test on 2023-24 (checked against real 2024-25). Three contenders, all logged in MLflow:
# MAGIC a rule of thumb, logistic regression, XGBoost. XGBoost is explained with SHAP, checked for fairness, and registered in Unity Catalog.

# COMMAND ----------

# MAGIC %pip install mlflow==3.18.2 xgboost==3.4.1 shap==0.54.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

CATALOG = "nj_education"
MODEL_NAME = f"{CATALOG}.ml.chronic_absenteeism_risk"
HIGH_RISK_PCT = 20.0
LABEL = "label_high_risk_next_year"
FEATURES = [
    "chronic_absent_pct", "prev_year_chronic_pct", "change_from_prev_year",
    "chronic_pct_economically_disadvantaged", "chronic_pct_students_with_disabilities",
    "chronic_pct_black", "chronic_pct_hispanic", "chronic_pct_multilingual_learners",
    "pct_no_absences", "pct_absent_7_to_10",
    "pct_female", "pct_econ_disadvantaged", "pct_disabilities", "pct_multilingual",
    "pct_homeless", "pct_foster_care", "pct_military", "pct_migrant",
    "students_per_teacher", "students_per_counselor", "students_per_nurse",
    "covid_era",
]

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"/Users/{user}/nj_chronic_absenteeism")

# COMMAND ----------

pdf = spark.table(f"{CATALOG}.gold.ml_features").filter("split IN ('train', 'test')").toPandas()
train = pdf[pdf["split"] == "train"]
test = pdf[pdf["split"] == "test"].reset_index(drop=True)

X_train = train[FEATURES].astype("float64")
y_train = train[LABEL].astype(int).to_numpy()
X_test = test[FEATURES].astype("float64")
y_test = test[LABEL].astype(int).to_numpy()
print(f"train {X_train.shape}, test {X_test.shape}")
print(f"high-risk share: train {y_train.mean():.1%}, test {y_test.mean():.1%}")


def scores(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }

# COMMAND ----------

results = {}

with mlflow.start_run(run_name="rule_of_thumb"):
    prob = (X_test["chronic_absent_pct"].to_numpy() >= HIGH_RISK_PCT).astype(float)
    results["rule_of_thumb"] = scores(y_test, prob)
    mlflow.log_param("model", "rule: high this year means high next year")
    mlflow.log_metrics(results["rule_of_thumb"])

logreg = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
])
with mlflow.start_run(run_name="logistic_regression"):
    logreg.fit(X_train, y_train)
    results["logistic_regression"] = scores(y_test, logreg.predict_proba(X_test)[:, 1])
    mlflow.log_params({"model": "logistic_regression", "class_weight": "balanced", "imputer": "median"})
    mlflow.log_metrics(results["logistic_regression"])

pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
xgb_params = {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8,
              "colsample_bytree": 0.8, "scale_pos_weight": pos_weight, "random_state": 42}
xgb = XGBClassifier(eval_metric="aucpr", **xgb_params)
with mlflow.start_run(run_name="xgboost") as xgb_run:
    xgb.fit(X_train, y_train)
    xgb_prob = xgb.predict_proba(X_test)[:, 1]
    results["xgboost"] = scores(y_test, xgb_prob)
    mlflow.log_params({"model": "xgboost", **{k: round(v, 3) if isinstance(v, float) else v for k, v in xgb_params.items()}})
    mlflow.log_metrics(results["xgboost"])

comparison = pd.DataFrame(results).T.round(3).reset_index(names="model")
display(comparison)

# COMMAND ----------

with mlflow.start_run(run_id=xgb_run.info.run_id):
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_test)
    importance = (
        pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap.summary_plot(shap_values, X_test, show=False, max_display=12)
    plt.tight_layout()
    mlflow.log_figure(plt.gcf(), "shap_summary.png")
    plt.show()
    mlflow.log_table(importance, "shap_importance.json")

display(importance.head(12))

# COMMAND ----------

bands = pd.cut(test["pct_econ_disadvantaged"], bins=[-0.1, 25, 50, 100.1],
               labels=["1 low poverty (under 25%)", "2 mid poverty (25-50%)", "3 high poverty (50%+)"])
pred = (xgb_prob >= 0.5).astype(int)
fair_rows = []
for band in bands.cat.categories:
    mask = (bands == band).to_numpy()
    yt, yp = y_test[mask], pred[mask]
    fair_rows.append({
        "poverty_band": band,
        "schools": int(mask.sum()),
        "actual_high_risk": int(yt.sum()),
        "recall": round(recall_score(yt, yp, zero_division=0), 3),
        "precision": round(precision_score(yt, yp, zero_division=0), 3),
        "false_positive_rate": round(float(((yp == 1) & (yt == 0)).sum() / max(int((yt == 0).sum()), 1)), 3),
    })
fairness = pd.DataFrame(fair_rows)
with mlflow.start_run(run_id=xgb_run.info.run_id):
    mlflow.log_table(fairness, "fairness_by_poverty_band.json")
display(fairness)

# COMMAND ----------

with mlflow.start_run(run_id=xgb_run.info.run_id):
    model_info = mlflow.xgboost.log_model(
        xgb, name="model", signature=infer_signature(X_test, xgb_prob),
        input_example=X_test.head(5), registered_model_name=MODEL_NAME,
    )
version = model_info.registered_model_version
MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
print(f"Registered {MODEL_NAME} version {version} with alias 'champion'")

# COMMAND ----------

for name, frame in {"model_comparison": comparison, "feature_importance": importance, "fairness_report": fairness}.items():
    spark.createDataFrame(frame).write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{CATALOG}.ml.{name}")
    print(f"saved {CATALOG}.ml.{name}")
