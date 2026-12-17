# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Bronze: raw CSVs to Delta tables
# MAGIC Every value stays text, exactly as NJ published it. Columns are matched by name across years.

# COMMAND ----------

import re
from functools import reduce

from pyspark.sql import functions as F

CATALOG = "nj_education"
LANDING = f"/Volumes/{CATALOG}/bronze/landing"
TABLES = ["chronic_absenteeism", "days_absent", "enrollment_groups", "staff_ratios"]


def clean_name(name):
    keep_underscore = name.startswith("_")
    out = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    if out[:1].isdigit():
        out = "c_" + out
    return "_" + out if keep_underscore else out


def read_one_csv(path):
    df = (
        spark.read.option("header", True)
        .option("inferSchema", False)
        .option("multiLine", True)
        .option("escape", '"')
        .csv(path)
    )
    return df.toDF(*[clean_name(c) for c in df.columns])

# COMMAND ----------

for table in TABLES:
    files = sorted(f.path for f in dbutils.fs.ls(f"{LANDING}/{table}") if f.path.endswith(".csv"))
    frames = [read_one_csv(p) for p in files]
    df = reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), frames)
    df = df.withColumn("_ingested_at", F.current_timestamp())
    full_name = f"{CATALOG}.bronze.{table}"
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(full_name)
    spark.sql(f"COMMENT ON TABLE {full_name} IS 'Raw NJ SPR tab, all columns as text, one CSV per school year'")
    print(f"{full_name}: {spark.table(full_name).count():,} rows from {len(files)} files")

# COMMAND ----------

display(
    spark.sql(f"""
        SELECT _school_year, COUNT(*) AS rows
        FROM {CATALOG}.bronze.chronic_absenteeism
        GROUP BY _school_year
        ORDER BY _school_year
    """)
)
