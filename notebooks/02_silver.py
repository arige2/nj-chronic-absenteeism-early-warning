# Databricks notebook source
# MAGIC %md
# MAGIC # 02 Silver: clean, typed, standard names
# MAGIC Privacy-suppressed values (`*` or "less than 10 students") become NULL with a status flag, never 0.

# COMMAND ----------

from pyspark.sql import functions as F

CATALOG = "nj_education"

GROUP_NAMES = {
    "Schoolwide": "all_students",
    "All Students": "all_students",
    "American Indian or Alaska Native": "american_indian_alaska_native",
    "Asian, Native Hawaiian, or Pacific Islander": "asian_nhpi",
    "Asian, Native Hawaiian, or PacificIslander": "asian_nhpi",
    "Black or African American": "black",
    "Hispanic": "hispanic",
    "Hispanic/Latino": "hispanic",
    "Two or More Races": "two_or_more_races",
    "White": "white",
    "WHite": "white",
    "Female": "female",
    "Male": "male",
    "Non-Binary/Undesignated Gender": "non_binary_undesignated",
    "Economically Disadvantaged Students": "economically_disadvantaged",
    "Students with Disabilities": "students_with_disabilities",
    "English Learners": "multilingual_learners",
    "Multilingual Learners": "multilingual_learners",
    "Homeless Students": "homeless",
    "Students Experiencing Homelessness": "homeless",
    "Students in Foster Care": "foster_care",
    "Military-Connected Students": "military_connected",
    "Migrant Students": "migrant",
}

LONG_ENROLLMENT_NAMES = {
    "Female": "female",
    "Male": "male",
    "Econdis": "economically_disadvantaged_students",
    "Disability": "students_with_disabilities",
    "LEP": "english_learners",
    "ELL": "english_learners",
    "EL": "english_learners",
    "Homeless": "homeless_students",
    "Foster": "students_in_foster_care",
    "Military": "military_connected_students",
    "Migrant": "migrant_students",
}

NUMBER_PATTERN = r"^\s*[0-9]+(\.[0-9]+)?\s*(%|:1)?\s*$"

KEY_COLS = [
    "school_id", "county_code", "district_code", "school_code",
    "county_name", "district_name", "school_name",
    "school_year", "school_year_start",
]


def first_present(df, *names):
    cols = [F.col(n) for n in names if n in df.columns]
    return F.coalesce(*cols) if cols else F.lit(None).cast("string")


def to_number(col):
    text = F.trim(F.regexp_replace(col, ",", ""))
    return F.when(text.rlike(NUMBER_PATTERN), F.regexp_extract(text, r"([0-9]+(\.[0-9]+)?)", 1).cast("double"))


def value_status(col):
    text = F.trim(col)
    return (
        F.when(text.rlike(NUMBER_PATTERN), "reported")
        .when((text == "*") | text.rlike("(?i)less than 10"), "suppressed")
        .when(text == "N", "not_reported")
        .when(text.isNull() | (text == ""), "missing")
        .otherwise("other")
    )


def with_keys(df):
    df = df.filter(F.col("schoolcode").rlike(r"^[0-9]{3}$"))
    if "schoolyear" in df.columns:
        df = df.filter(F.col("schoolyear").isNull() | (F.substring("schoolyear", 1, 4) == F.substring("_school_year", 1, 4)))
    return (
        df.withColumn("county_code", F.col("countycode"))
        .withColumn("district_code", F.col("districtcode"))
        .withColumn("school_code", F.col("schoolcode"))
        .withColumn("school_id", F.concat_ws("-", "countycode", "districtcode", "schoolcode"))
        .withColumn("county_name", first_present(df, "countyname"))
        .withColumn("district_name", first_present(df, "districtname"))
        .withColumn("school_name", first_present(df, "schoolname"))
        .withColumn("school_year", F.col("_school_year"))
        .withColumn("school_year_start", F.substring("_school_year", 1, 4).cast("int"))
    )


def save(df, table, keys, comment):
    full_name = f"{CATALOG}.silver.{table}"
    dupes = df.groupBy(*keys).count().filter("count > 1").count()
    df = df.dropDuplicates(keys)
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(full_name)
    spark.sql(f"COMMENT ON TABLE {full_name} IS '{comment}'")
    print(f"{full_name}: {spark.table(full_name).count():,} rows, {dupes} duplicate keys removed")

# COMMAND ----------

b = spark.table(f"{CATALOG}.bronze.chronic_absenteeism")
rate_text = first_present(b, "chronicabsenteeismrate_school", "chronic_abs_pct", "schoolpercent")
count_text = first_present(b, "studentschronicallyabsent_school", "chronic_abs_count")
group_map = F.create_map(*[F.lit(x) for pair in GROUP_NAMES.items() for x in pair])

chronic = (
    with_keys(b)
    .withColumn("student_group_raw", F.trim("studentgroup"))
    .withColumn("student_group", group_map[F.trim("studentgroup")])
    .withColumn("chronic_absent_pct", to_number(rate_text))
    .withColumn("chronic_absent_count", to_number(count_text).cast("int"))
    .withColumn("rate_status", value_status(rate_text))
    .select(*KEY_COLS, "student_group", "student_group_raw", "chronic_absent_pct", "chronic_absent_count", "rate_status", "_source_file")
)
save(chronic, "chronic_absenteeism", ["school_id", "school_year", "student_group"],
     "Chronic absenteeism rate per school, year and student group. NULL rate = suppressed or not reported, see rate_status")

# COMMAND ----------

b = spark.table(f"{CATALOG}.bronze.days_absent")
if "subgroup" in b.columns:
    b = b.filter(F.col("subgroup").isNull())
days = (
    with_keys(b)
    .withColumn("pct_no_absences", to_number(first_present(b, "absent0pctdays", "c_0_absences", "abs_0")))
    .withColumn("pct_absent_7_to_10", to_number(first_present(b, "absent7_0to9_9pctdays", "c_7_to_9_9_absences")))
    .select(*KEY_COLS, "pct_no_absences", "pct_absent_7_to_10")
)
save(days, "days_absent", ["school_id", "school_year"],
     "Share of students by days absent. pct_absent_7_to_10 = near-chronic group, only 2023-24 onwards")

# COMMAND ----------

b = spark.table(f"{CATALOG}.bronze.enrollment_groups")
if "percent" in b.columns:
    long_map = F.create_map(*[F.lit(x) for pair in LONG_ENROLLMENT_NAMES.items() for x in pair])
    long_rows = b.filter(F.col("percent").isNotNull() & F.col("studentgroup").isNotNull())
    wide_rows = b.filter(F.col("percent").isNull())
    pivoted = (
        long_rows.withColumn("measure", long_map[F.trim("studentgroup")])
        .filter(F.col("measure").isNotNull())
        .groupBy("countycode", "districtcode", "schoolcode", "_school_year")
        .pivot("measure", sorted(set(LONG_ENROLLMENT_NAMES.values())))
        .agg(F.first("percent"))
    )
    b = wide_rows.unionByName(pivoted, allowMissingColumns=True)

enroll = (
    with_keys(b)
    .withColumn("pct_female", to_number(first_present(b, "female")))
    .withColumn("pct_econ_disadvantaged", to_number(first_present(b, "economically_disadvantaged_students")))
    .withColumn("pct_disabilities", to_number(first_present(b, "students_with_disabilities")))
    .withColumn("pct_multilingual", to_number(first_present(b, "multilingual_learners", "english_learners")))
    .withColumn("pct_homeless", to_number(first_present(b, "students_experiencing_homelessness", "homeless_students")))
    .withColumn("pct_foster_care", to_number(first_present(b, "students_in_foster_care")))
    .withColumn("pct_military", to_number(first_present(b, "military_connected_students")))
    .withColumn("pct_migrant", to_number(first_present(b, "migrant_students")))
    .select(*KEY_COLS, "pct_female", "pct_econ_disadvantaged", "pct_disabilities", "pct_multilingual",
            "pct_homeless", "pct_foster_care", "pct_military", "pct_migrant")
)
save(enroll, "enrollment_groups", ["school_id", "school_year"], "Percent of enrolled students in each student group")

# COMMAND ----------

b = spark.table(f"{CATALOG}.bronze.staff_ratios")
staff = (
    with_keys(b)
    .withColumn("students_per_teacher", to_number(first_present(b, "student_teacher_school")))
    .withColumn("students_per_counselor", to_number(first_present(b, "student_counselor_school")))
    .withColumn("students_per_nurse", to_number(first_present(b, "student_nurse_school")))
    .select(*KEY_COLS, "students_per_teacher", "students_per_counselor", "students_per_nurse")
)
save(staff, "staff_ratios", ["school_id", "school_year"], "Students per teacher, counselor and nurse at the school")

# COMMAND ----------

display(spark.sql(f"""
    SELECT school_year,
           COUNT(*) AS rows,
           SUM(CASE WHEN student_group IS NULL THEN 1 ELSE 0 END) AS unmapped_groups,
           SUM(CASE WHEN rate_status = 'reported' THEN 1 ELSE 0 END) AS reported,
           SUM(CASE WHEN rate_status = 'suppressed' THEN 1 ELSE 0 END) AS suppressed,
           SUM(CASE WHEN rate_status = 'not_reported' THEN 1 ELSE 0 END) AS not_reported,
           SUM(CASE WHEN rate_status IN ('missing', 'other') THEN 1 ELSE 0 END) AS odd,
           ROUND(MAX(chronic_absent_pct), 1) AS max_pct,
           ROUND(AVG(CASE WHEN student_group = 'all_students' THEN chronic_absent_pct END), 1) AS avg_school_pct
    FROM {CATALOG}.silver.chronic_absenteeism
    GROUP BY school_year
    ORDER BY school_year
"""))

# COMMAND ----------

display(spark.sql(f"""
    SELECT 'days_absent' AS tbl, school_year, COUNT(*) AS rows, COUNT(pct_no_absences) AS filled FROM {CATALOG}.silver.days_absent GROUP BY ALL
    UNION ALL
    SELECT 'enrollment_groups', school_year, COUNT(*), COUNT(pct_econ_disadvantaged) FROM {CATALOG}.silver.enrollment_groups GROUP BY ALL
    UNION ALL
    SELECT 'staff_ratios', school_year, COUNT(*), COUNT(students_per_teacher) FROM {CATALOG}.silver.staff_ratios GROUP BY ALL
    ORDER BY 1, 2
"""))
