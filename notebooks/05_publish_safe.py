# Databricks notebook source
# MAGIC %md
# MAGIC # 05 Publish safe: FERPA-style small-count masking for public outputs
# MAGIC Counts under 10 students are hidden. Only `gold.public_school_year` is used for Tableau Public.

# COMMAND ----------

CATALOG = "nj_education"
MIN_CELL = 10

spark.sql(f"""
    CREATE OR REPLACE FUNCTION {CATALOG}.gold.mask_small_count(cnt INT)
    RETURNS INT
    COMMENT 'FERPA-style small cell suppression: student counts under {MIN_CELL} are returned as NULL'
    RETURN CASE WHEN cnt < {MIN_CELL} THEN NULL ELSE cnt END
""")
print("Created function gold.mask_small_count")

# COMMAND ----------

public = spark.sql(f"""
    SELECT f.school_year,
           f.school_year_start,
           f.school_id,
           d.school_name,
           d.district_name,
           d.county_name,
           f.county_code,
           f.chronic_absent_pct,
           {CATALOG}.gold.mask_small_count(f.chronic_absent_count) AS chronic_absent_count,
           COALESCE(f.chronic_absent_count < {MIN_CELL}, false) AS count_masked,
           CASE
               WHEN f.chronic_absent_pct >= 30 THEN '5 extreme (30%+)'
               WHEN f.chronic_absent_pct >= 20 THEN '4 high (20-30%)'
               WHEN f.chronic_absent_pct >= 10 THEN '3 significant (10-20%)'
               WHEN f.chronic_absent_pct >= 5 THEN '2 modest (5-10%)'
               ELSE '1 low (under 5%)'
           END AS absenteeism_level,
           f.chronic_pct_economically_disadvantaged,
           f.chronic_pct_students_with_disabilities,
           f.chronic_pct_black,
           f.chronic_pct_hispanic,
           f.chronic_pct_multilingual_learners,
           f.pct_econ_disadvantaged,
           f.pct_disabilities,
           f.pct_multilingual,
           f.students_per_teacher,
           f.covid_era
    FROM {CATALOG}.gold.fct_school_year f
    LEFT JOIN {CATALOG}.gold.dim_school d USING (school_id)
    WHERE f.chronic_absent_pct IS NOT NULL
""")

full_name = f"{CATALOG}.gold.public_school_year"
public.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(full_name)
spark.sql(f"COMMENT ON TABLE {full_name} IS 'Public-safe school-year table for Tableau: counts under {MIN_CELL} masked'")

# COMMAND ----------

check = spark.sql(f"""
    SELECT COUNT(*) AS rows,
           SUM(CASE WHEN count_masked THEN 1 ELSE 0 END) AS counts_masked,
           SUM(CASE WHEN chronic_absent_count < {MIN_CELL} THEN 1 ELSE 0 END) AS small_counts_left
    FROM {full_name}
""").first()
print(f"{full_name}: {check['rows']:,} rows, {check['counts_masked']:,} small counts masked")
if check["small_counts_left"] != 0:
    raise Exception(f"Privacy check failed: {check['small_counts_left']} counts under {MIN_CELL} are still visible")
print("Privacy check passed: no count under 10 is visible")

# COMMAND ----------

display(spark.sql(f"""
    SELECT school_year, absenteeism_level, COUNT(*) AS schools
    FROM {full_name}
    GROUP BY ALL
    ORDER BY school_year, absenteeism_level
"""))
