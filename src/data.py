"""Download, audit and project the UCI course onto a minimal five-column file."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIG = ROOT / "visualizations"
ARCHIVE = DATA / "source.zip"
URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
SHA = "a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f"
FEATURES = ["study_band", "absences", "period_1", "period_2"]
TARGET = "final_grade"


def download():
    DATA.mkdir(exist_ok=True)
    try:
        with urlopen(URL, timeout=60) as response:
            ARCHIVE.write_bytes(response.read())
    except URLError:
        if sys.platform != "win32":
            raise
        subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                        f"Invoke-WebRequest -UseBasicParsing '{URL}' -OutFile source.zip -ErrorAction Stop"],
                       cwd=DATA, check=True)


def clean(raw):
    # Different students can have identical grades. Deduplicate full records only.
    fields = ["studytime", "absences", "G1", "G2", "G3"]
    d = raw.drop_duplicates()[fields].copy()
    original_missing = int(d.isna().sum().sum())
    for key, low, high in zip(fields, [1, 0, 0, 0, 0], [4, 93, 20, 20, 20]):
        v = pd.to_numeric(d[key], errors="coerce")
        d[key] = v.where(v.between(low, high) & (v % 1 == 0))
    invalid = int(d.isna().sum().sum()) - original_missing
    dropped = int(d.G3.isna().sum())
    d = d.dropna(subset=["G3"]).reset_index(drop=True)
    d[["G1", "G2", "G3"]] *= 5
    d.columns = FEATURES + [TARGET]
    return d, dict(raw_rows=len(raw), columns=len(raw.columns),
                   duplicates=int(raw.duplicated().sum()), missing=original_missing,
                   invalid=invalid, dropped_targets=dropped, kept=len(d),
                   zero_grades=int((d[TARGET] == 0).sum()))


def prepare():
    if not ARCHIVE.exists():
        download()
    with ZipFile(ARCHIVE) as outer, ZipFile(BytesIO(outer.read("student.zip"))) as inner:
        payload = inner.read("student-por.csv")
    if sha256(payload).hexdigest() != SHA:
        raise ValueError("Source file changed. Check UCI provenance before training.")
    d, audit = clean(pd.read_csv(BytesIO(payload), sep=";"))
    d.to_csv(DATA / "course.csv", index=False)
    return d, audit


if __name__ == "__main__":
    download()
    print(prepare()[1])
