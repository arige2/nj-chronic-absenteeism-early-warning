from pathlib import Path

from openpyxl import load_workbook

RAW_DIR = Path("data/raw")
WORDS = ["absen", "chronic", "attend"]

for path in sorted(RAW_DIR.glob("*_SchoolDetail.xlsx")):
    wb = load_workbook(path, read_only=True)
    print("=" * 60)
    print(path.name[:9])
    for name in wb.sheetnames:
        if any(w in name.lower() for w in WORDS):
            ws = wb[name]
            for row in ws.iter_rows(min_row=1, max_row=10, values_only=True):
                if row and row[0] == "CountyCode":
                    cols = [c for c in row if c is not None]
                    print(f"  {name}: {cols}")
                    break
            else:
                print(f"  {name}: header not found in first 10 rows")
    wb.close()
