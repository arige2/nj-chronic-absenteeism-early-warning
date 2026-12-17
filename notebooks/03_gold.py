# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Gold: school dimension, school-year fact, ML features
# MAGIC High risk = 20% or more students chronically absent (Attendance Works "high" level).

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

CATALOG = "nj_education"
HIGH_RISK_PCT = 20.0
TEST_YEAR_START = 2023
SCORE_YEAR_START = 2024
SUBGROUPS = ["economically_disadvantaged", "students_with_disabilities", "black", "hispanic", "multilingual_learners"]
KEYS = ["school_id", "school_year"]


def save(df, table, comment):
    full_name = f"{CATALOG}.gold.{table}"
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(full_name)
    spark.sql(f"COMMENT ON TABLE {full_name} IS '{comment}'")
    print(f"{full_name}: {spark.table(full_name).count():,} rows")

# COMMAND ----------

chronic = spark.table(f"{CATALOG}.silver.chronic_absenteeism")

latest_first = Window.partitionBy("school_id").orderBy(F.col("school_year_start").desc())
dim_school = (
    chronic.filter(F.col("school_name").isNotNull())
    .select("school_id", "county_code", "district_code", "school_code",
            "county_name", "district_name", "school_name", "school_year_start")
    .withColumn("rn", F.row_number().over(latest_first))
    .filter("rn = 1")
    .drop("rn")
    .withColumnRenamed("school_year_start", "last_seen_year_start")
)
save(dim_school, "dim_school", "One row per NJ school with its most recent name, district and county")

# COMMAND ----------

overall = chronic.filter("student_group = 'all_students'").select(
    *KEYS, "school_year_start", "chronic_absent_pct", "chronic_absent_count", "rate_status"
)

by_group = (
    chronic.filter(F.col("student_group").isin(SUBGROUPS))
    .groupBy(*KEYS)
    .pivot("student_group", SUBGROUPS)
    .agg(F.first("chronic_absent_pct"))
)
by_group = by_group.select(*KEYS, *[F.col(g).alias(f"chronic_pct_{g}") for g in SUBGROUPS])

days = spark.table(f"{CATALOG}.silver.days_absent").select(*KEYS, "pct_no_absences", "pct_absent_7_to_10")
enroll = spark.table(f"{CATALOG}.silver.enrollment_groups").drop(
    "county_code", "district_code", "school_code", "county_name", "district_name", "school_name", "school_year_start"
)
staff = spark.table(f"{CATALOG}.silver.staff_ratios").select(
    *KEYS, "students_per_teacher", "students_per_counselor", "students_per_nurse"
)

fct = (
    overall.join(by_group, KEYS, "left")
    .join(days, KEYS, "left")
    .join(enroll, KEYS, "left")
    .join(staff, KEYS, "left")
    .withColumn("county_code", F.split("school_id", "-")[0])
    .withColumn("covid_era", F.col("school_year_start").isin(2020, 2021).cast("int"))
)
save(fct, "fct_school_year", "One row per school and school year: overall and subgroup chronic absenteeism plus context")

# COMMAND ----------

f = spark.table(f"{CATALOG}.gold.fct_school_year")
next_year = f.select(
    "school_id", (F.col("school_year_start") - 1).alias("school_year_start"),
    F.col("chronic_absent_pct").alias("next_year_chronic_pct"),
)
prev_year = f.select(
    "school_id", (F.col("school_year_start") + 1).alias("school_year_start"),
    F.col("chronic_absent_pct").alias("prev_year_chronic_pct"),
)

ml = (
    f.join(next_year, ["school_id", "school_year_start"], "left")
    .join(prev_year, ["school_id", "school_year_start"], "left")
    .withColumn("change_from_prev_year", F.col("chronic_absent_pct") - F.col("prev_year_chronic_pct"))
    .withColumn(
        "label_high_risk_next_year",
        F.when(F.col("next_year_chronic_pct").isNotNull(), (F.col("next_year_chronic_pct") >= HIGH_RISK_PCT).cast("int")),
    )
    .withColumn(
        "split",
        F.when(F.col("school_year_start") == SCORE_YEAR_START, "score")
        .when(F.col("label_high_risk_next_year").isNull(), "no_label")
        .when(F.col("school_year_start") == TEST_YEAR_START, "test")
        .otherwise("train"),
    )
    .filter(F.col("chronic_absent_pct").isNotNull())
)
save(ml, "ml_features", "Model input: school-year features plus next-year high-risk label (>= 20 percent). split = train, test, score")

# COMMAND ----------

display(spark.sql(f"""
    SELECT school_year,
           COUNT(*) AS schools,
           ROUND(AVG(chronic_absent_pct), 1) AS avg_school_pct,
           ROUND(100 * AVG(CASE WHEN chronic_absent_pct >= {HIGH_RISK_PCT} THEN 1 ELSE 0 END), 1) AS pct_schools_high_risk
    FROM {CATALOG}.gold.fct_school_year
    WHERE chronic_absent_pct IS NOT NULL
    GROUP BY school_year
    ORDER BY school_year
"""))

# COMMAND ----------

display(spark.sql(f"""
    SELECT split, COUNT(*) AS rows, SUM(label_high_risk_next_year) AS high_risk_rows,
           ROUND(100 * AVG(label_high_risk_next_year), 1) AS pct_high_risk
    FROM {CATALOG}.gold.ml_features
    GROUP BY split
    ORDER BY split
"""))
