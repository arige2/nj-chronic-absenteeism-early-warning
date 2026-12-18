# Databricks notebook source
# MAGIC %md
# MAGIC # 04 Data quality: Great Expectations checks on silver and gold
# MAGIC Results are saved to `gold.dq_results`. The notebook fails if any rule fails, so a scheduled job stops before the model.

# COMMAND ----------

# MAGIC %pip install great_expectations==1.25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

from datetime import datetime, timezone

import great_expectations as gx
import great_expectations.expectations as gxe

CATALOG = "nj_education"
YEARS = ["2016-2017", "2017-2018", "2018-2019", "2020-2021", "2021-2022", "2022-2023", "2023-2024", "2024-2025"]
SCHOOL_ID_REGEX = r"^\d{2}-\d{4}-\d{3}$"

CHECKS = {
    "silver.chronic_absenteeism": [
        gxe.ExpectColumnValuesToNotBeNull(column="school_id"),
        gxe.ExpectColumnValuesToNotBeNull(column="student_group"),
        gxe.ExpectColumnValuesToMatchRegex(column="school_id", regex=SCHOOL_ID_REGEX),
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["school_id", "school_year", "student_group"]),
        gxe.ExpectColumnValuesToBeBetween(column="chronic_absent_pct", min_value=0, max_value=100),
        gxe.ExpectColumnValuesToBeInSet(column="rate_status", value_set=["reported", "suppressed", "not_reported"]),
        gxe.ExpectColumnValuesToBeInSet(column="school_year", value_set=YEARS),
    ],
    "gold.fct_school_year": [
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["school_id", "school_year"]),
        gxe.ExpectTableRowCountToBeBetween(min_value=15000, max_value=25000),
        gxe.ExpectColumnValuesToBeBetween(column="chronic_absent_pct", min_value=0, max_value=100),
        gxe.ExpectColumnValuesToBeBetween(column="pct_econ_disadvantaged", min_value=0, max_value=100),
        gxe.ExpectColumnValuesToBeBetween(column="students_per_teacher", min_value=1, max_value=100, mostly=0.99),
        gxe.ExpectColumnValuesToBeInSet(column="covid_era", value_set=[0, 1]),
    ],
    "gold.ml_features": [
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["school_id", "school_year_start"]),
        gxe.ExpectColumnValuesToBeInSet(column="label_high_risk_next_year", value_set=[0, 1]),
        gxe.ExpectColumnValuesToBeInSet(column="split", value_set=["train", "test", "score", "no_label"]),
        gxe.ExpectColumnValuesToNotBeNull(column="chronic_absent_pct"),
    ],
}

# COMMAND ----------

context = gx.get_context(mode="ephemeral")
source = context.data_sources.add_spark(name="nj_spark")
run_at = datetime.now(timezone.utc)
rows = []

for table, expectations in CHECKS.items():
    asset = source.add_dataframe_asset(name=table.replace(".", "_"))
    batch_def = asset.add_batch_definition_whole_dataframe("whole_table")
    batch = batch_def.get_batch(batch_parameters={"dataframe": spark.table(f"{CATALOG}.{table}")})
    suite = context.suites.add(gx.ExpectationSuite(name=table.replace(".", "_")))
    for expectation in expectations:
        suite.add_expectation(expectation)
    result = batch.validate(suite)
    for r in result.results:
        cfg = r.expectation_config
        rows.append((
            run_at, table, cfg.type, cfg.kwargs.get("column") or str(cfg.kwargs.get("column_list", "")),
            bool(r.success), r.result.get("unexpected_count"),
        ))
    print(f"{table}: {result.statistics['successful_expectations']}/{result.statistics['evaluated_expectations']} rules passed")

# COMMAND ----------

dq = spark.createDataFrame(
    rows, "run_at timestamp, table_name string, rule string, column_name string, passed boolean, unexpected_count long"
)
dq.write.mode("append").saveAsTable(f"{CATALOG}.gold.dq_results")
display(dq)

# COMMAND ----------

failed = [r for r in rows if not r[4]]
if failed:
    raise Exception(f"{len(failed)} data quality rule(s) failed: {[(r[1], r[2], r[3]) for r in failed]}")
print("All data quality rules passed")
