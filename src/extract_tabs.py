from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/bronze")

TABS = {
    "chronic_absenteeism": ["ChronicAbsenteeism", "ChronicAbsenteeismStudentGroup"],
    "days_absent": ["DaysAbsent"],
    "enrollment_groups": ["EnrollmentTrendsByStudentGroup"],
    "staff_ratios": ["StudentToStaffRatios"],
}

SKIP_YEARS = {"2015-2016"}


def find_header(xl, sheet):
    top = xl.parse(sheet, header=None, nrows=10, dtype=str)
    for i, value in enumerate(top.iloc[:, 0]):
        if value == "CountyCode":
            return i
    return None


def extract_year(path):
    year = path.name[:9]
    xl = pd.ExcelFile(path)
    for table, candidates in TABS.items():
        sheet = next((s for s in candidates if s in xl.sheet_names), None)
        if sheet is None:
            print(f"{year} {table}: no tab found, skipping")
            continue
        header = find_header(xl, sheet)
        if header is None:
            print(f"{year} {table}: header not found in {sheet}, skipping")
            continue
        df = xl.parse(sheet, header=header, dtype=str)
        df = df.dropna(how="all")
        df["_school_year"] = year
        df["_source_file"] = path.name
        df["_source_sheet"] = sheet
        out = OUT_DIR / table / f"{year}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"{year} {table}: {len(df):,} rows from '{sheet}' -> {out}")


def main():
    for path in sorted(RAW_DIR.glob("*_SchoolDetail.xlsx")):
        if path.name[:9] in SKIP_YEARS:
            print(f"{path.name[:9]}: skipped on purpose (different format)")
            continue
        extract_year(path)


if __name__ == "__main__":
    main()

