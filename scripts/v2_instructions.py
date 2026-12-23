"""Write docs/instructions_v2.csv: every instruction the version 2 robot can get, and if it was trained on it.

    python scripts/v2_instructions.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ita_policy.understand import all_instructions  # noqa: E402

rows = all_instructions()
with open(ROOT / "docs/instructions_v2.csv", "w", newline="", encoding="utf8") as f:
    out = csv.DictWriter(f, rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
print(f"{len(rows)} instructions, {sum(r['trained'] == 'yes' for r in rows)} trained, "
      f"{sum(r['trained'] == 'no' for r in rows)} never trained")
