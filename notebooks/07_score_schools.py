np.round(prob

# Databricks notebook source
# MAGIC %md
# MAGIC # 07 Score: risk of high chronic absenteeism in 2025-26 for every NJ school
# MAGIC Loads the `champion` model from Unity Catalog, scores 2024-25 report cards, and adds the top 3 reasons (SHAP) for each school.

# COMMAND ----------

# MAGIC %pip install "mlflow>=3.1" "xgboost>=2.1" "shap>=0.46"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
from mlflow import MlflowClient

CATALOG = "nj_education"
MODEL_NAME = f"{CATALOG}.ml.chronic_absenteeism_risk"
PREDICTED_YEAR = "2025-2026"
FEATURE_LABELS = {
    "chronic_absent_pct": "high absenteeism this year",
    "prev_year_chronic_pct": "high absenteeism last year",
    "change_from_prev_year": "absenteeism rising",
    "chronic_pct_economically_disadvantaged": "low-income students often absent",
    "chronic_pct_students_with_disabilities": "students with disabilities often absent",
    "chronic_pct_black": "Black students often absent",
    "chronic_pct_hispanic": "Hispanic students often absent",
    "chronic_pct_multilingual_learners": "multilingual learners often absent",
    "pct_no_absences": "share with zero absences",
    "pct_absent_7_to_10": "many students close to chronic",
    "pct_female": "gender mix",
    "pct_econ_disadvantaged": "many low-income students",
    "pct_disabilities": "many students with disabilities",
    "pct_multilingual": "many multilingual learners",
    "pct_homeless": "students experiencing homelessness",
    "pct_foster_care": "students in foster care",
    "pct_military": "military-connected students",
    "pct_migrant": "migrant students",
    "students_per_teacher": "students per teacher",
    "students_per_counselor": "students per counselor",
    "students_per_nurse": "students per nurse",
    "covid_era": "COVID-era year",
}
FEATURES = list(FEATURE_LABELS)

mlflow.set_registry_uri("databricks-uc")
version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@champion")
print(f"Loaded {MODEL_NAME} version {version}")

# COMMAND ----------

pdf = spark.table(f"{CATALOG}.gold.ml_features").filter("split = 'score'").toPandas()
X = pdf[FEATURES].astype("float64")
prob = model.predict_proba(X)[:, 1]

shap_values = shap.TreeExplainer(model).shap_values(X)
top3 = np.argsort(-shap_values, axis=1)[:, :3]
reasons = ["; ".join(FEATURE_LABELS[f] for f in np.array(FEATURES)[row]) for row in top3]

scores = pd.DataFrame({
    "school_id": pdf["school_id"],
    "based_on_year": pdf["school_year"],
    "predicted_year": PREDICTED_YEAR,
    "current_chronic_pct": pdf["chronic_absent_pct"],
    "risk_probability": np.round(prob.astype("float64"), 3),
    "risk_tier": pd.cut(prob, bins=[-0.01, 0.3, 0.5, 0.7, 1.01],
                        labels=["4 low", "3 watch", "2 likely", "1 very likely"]).astype(str),
    "top_reasons": reasons,
    "model_version": str(version),
})
scores["risk_rank"] = scores["risk_probability"].rank(ascending=False, method="min").astype(int)

spark.createDataFrame(scores).write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{CATALOG}.ml.risk_scores")
print(f"saved {CATALOG}.ml.risk_scores: {len(scores):,} schools")

# COMMAND ----------

spark.sql(f"""
    CREATE OR REPLACE TABLE {CATALOG}.gold.public_risk_scores
    COMMENT 'Public-safe 2025-26 risk scores with school names for Tableau'
    AS
    SELECT r.risk_rank, r.school_id, d.school_name, d.district_name, d.county_name,
           r.current_chronic_pct, r.risk_probability, r.risk_tier, r.top_reasons,
           r.based_on_year, r.predicted_year, r.model_version
    FROM {CATALOG}.ml.risk_scores r
    LEFT JOIN {CATALOG}.gold.dim_school d USING (school_id)
""")
print(f"saved {CATALOG}.gold.public_risk_scores")

# COMMAND ----------

display(spark.sql(f"""
    SELECT risk_tier, COUNT(*) AS schools, ROUND(AVG(current_chronic_pct), 1) AS avg_current_pct
    FROM {CATALOG}.gold.public_risk_scores
    GROUP BY risk_tier
    ORDER BY risk_tier
"""))

# COMMAND ----------

display(spark.sql(f"""
    SELECT risk_rank, school_name, district_name, county_name, current_chronic_pct, risk_probability, top_reasons
    FROM {CATALOG}.gold.public_risk_scores
    ORDER BY risk_rank
    LIMIT 15
"""))
