from pathlib import Path

from openpyxl import load_workbook

RAW_DIR = Path("data/raw")
KEY_SHEETS = [
    "ChronicAbsenteeismTrends",
    "DaysAbsent",
    "EnrollmentTrendsByStudentGroup",
    "StudentToStaffRatios",
]


def header_row(ws):
    for i, row in enumerate(ws.iter_rows(min_row=1, max_row=10, values_only=True), start=1):
        if row and row[0] == "CountyCode":
            return i, [c for c in row if c is not None]
    return None, []


for path in sorted(RAW_DIR.glob("*_SchoolDetail.xlsx")):
    wb = load_workbook(path, read_only=True)
    year = path.name[:9]
    print("=" * 60)
    print(year, "tabs:", len(wb.sheetnames))
    for name in KEY_SHEETS:
        if name not in wb.sheetnames:
            print(f"  {name}: MISSING")
            continue
        row_no, cols = header_row(wb[name])
        print(f"  {name}: header on row {row_no}, columns {cols[6:]}")
    wb.close()
