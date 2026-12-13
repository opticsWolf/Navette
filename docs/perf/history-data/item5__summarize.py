from collections import Counter
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
records = [json.loads(row) for row in (root / "item5_trials.jsonl").read_text().splitlines()]
stages = ("baseline", "p1", "p2", "p3", "p4")
threads = ("1", "8", "16", "default")
assert len(records) == len(stages) * len(threads) * 6
for key in ("exit", "merit", "merit_fingerprint", "residual_sha256", "refine_fingerprint",
            "refine_thickness_sha256"):
    print(key, dict(Counter(record[key] for record in records)))

def medians(metric):
    values = {}
    print("\n" + metric)
    for count in threads:
        values[count] = {}
        for stage in stages:
            rows = {r["round"]: r[metric] for r in records
                    if r["threads"] == count and r["stage"] == stage}
            assert tuple(sorted(rows)) == tuple(range(1, 7))
            values[count][stage] = rows
        print(count, " | ".join(f"{median(m.values()):.3f} [{min(m.values()):.3f},{max(m.values()):.3f}]"
                                 for m in values[count].values()))
    print("relative to preceding stage, last column relative to baseline")
    for count, grouped in values.items():
        changes = []
        for before, after in zip(stages[:-1] + stages[:1], stages[1:] + stages[-1:]):
            rates = [100 * (grouped[after][i] / prior - 1) for i, prior in grouped[before].items()]
            overall = 100 * (median(grouped[after].values()) / median(grouped[before].values()) - 1)
            changes.append(f"{overall:+.1f}% ({median(rates):+.1f}% paired)")
        print(count, " | ".join(changes))

medians("simulate_us")
medians("refine_us")
