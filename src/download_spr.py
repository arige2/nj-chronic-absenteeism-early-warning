import time
import urllib.request
from pathlib import Path

BASE_URL = "https://www.nj.gov/education/sprreports/download/DataFiles/{year}/Database_SchoolDetail.xlsx"
RAW_DIR = Path("data/raw")
YEARS = [f"{y}-{y + 1}" for y in range(2015, 2025)]


def download_year(year):
    target = RAW_DIR / f"{year}_SchoolDetail.xlsx"
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"{year}: already downloaded, skipping")
        return target
    url = BASE_URL.format(year=year)
    print(f"{year}: downloading {url}")
    start = time.time()
    urllib.request.urlretrieve(url, target)
    size_mb = target.stat().st_size / 1_000_000
    print(f"{year}: saved {size_mb:.1f} MB in {time.time() - start:.0f}s")
    return target


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        download_year(year)
    print("done:", len(list(RAW_DIR.glob("*_SchoolDetail.xlsx"))), "files")


if __name__ == "__main__":
    main()

