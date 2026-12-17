import pandas as pd

FILE = "data/raw/2024-2025_SchoolDetail.xlsx"
SHEETS = [
    "HeaderContact",
    "ChronicAbsenteeismTrends",
    "ChronicAbsenteeismStudentGroup",
    "DaysAbsent",
    "EnrollmentTrendsByStudentGroup",
    "StudentToStaffRatios",
]

for name in SHEETS:
    df = pd.read_excel(FILE, sheet_name=name, nrows=3)
    print("=" * 60)
    print(name)
    print("columns:", list(df.columns))
    print(df.head(3).to_string())
