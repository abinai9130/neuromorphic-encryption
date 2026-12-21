"""Descriptive summaries with equal weight per numbered file."""
import csv
from pathlib import Path
from statistics import median
import sys

from audit_exports import read_blocks


def summaries(root, manifest):
    groups = {"all": set(range(1, 16)), "excluding_decoder_errors": set(range(1, 16)),
              "strict_video_available": set()}
    with manifest.open() as f:
        for row in csv.DictReader(f):
            i = int(row["output"])
            if row["decoder_messages"] == "True":
                groups["excluding_decoder_errors"].discard(i)
            elif row["decoder_messages"] == "False" and row["count_check"] == "match":
                groups["strict_video_available"].add(i)
    groups["strict_except_13_14"] = groups["strict_video_available"] - {13,14}
    for group, indices in groups.items():
        records = []
        for i in sorted(indices):
            path, = root.rglob(f"output{i}.txt")
            records.append(read_blocks(path))
        for trim in (False, True):
            row = dict(group=group, endpoints="excluded" if trim else "included",
                       files=len(indices), entries_per_block=sum(len(a)-2*trim for a,b in records))
            for key, col in zip("ab", zip(*records), strict=True):
                values = [median(x[1:-1] if trim else x) for x in col]
                row[key+"_median_of_medians"] = round(median(values), 9)
                row[key+"_min_median"] = round(min(values), 9)
                row[key+"_max_median"] = round(max(values), 9)
            yield row


if __name__ == "__main__":
    rows = list(summaries(Path(sys.argv[1]), Path(sys.argv[2])))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
