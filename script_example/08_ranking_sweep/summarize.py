import os
import statistics
from collections import Counter

import paths
import records

DIRECTORY = os.path.join(paths.RESULTS, "08_ranking_sweep")


def differs(row):
    return row["one_factor_successor"] != row["joint_successor"]


def cause(row):
    if not differs(row):
        return "same successor"
    if float(row["isolated_gain_of_joint_successor"]) <= 1.001:
        return "zero isolated gain"
    return "shot-lane saturation"


def main():
    cases = records.read_rows("cases.csv", DIRECTORY)
    ranked = [row for row in cases if row["outcome"] == "ranked"]
    disagreements = [row for row in ranked if differs(row)]
    print("cases: {}".format(len(cases)))
    for workload in ("ml", "chemistry", "optimization", "simulation"):
        print("  {:<14}{}".format(workload, dict(Counter(row["outcome"] for row in cases if row["workload"] == workload))))
    print("outcomes: {}".format(dict(Counter(row["outcome"] for row in cases))))
    print("first target: {}".format(dict(Counter(row["first_target"] for row in ranked))))
    print("one-factor successor: {}".format(dict(Counter(row["one_factor_successor"] for row in ranked))))
    print("joint successor: {}".format(dict(Counter(row["joint_successor"] for row in ranked))))
    summary = []
    for overlap in ("0.0", "0.5", "1.0"):
        group = [row for row in ranked if row["overlap_rho"] == overlap]
        count = sum(differs(row) for row in group)
        summary.append({"overlap": overlap, "ranked": len(group), "different_successor": count})
        print("overlap {}: different successor in {} of {}".format(overlap, count, len(group)))
    print("cause: {}".format(dict(Counter(cause(row) for row in ranked))))
    print("cause by first target: {}".format(dict(Counter((cause(row), row["first_target"]) for row in ranked))))
    ratios = [float(row["one_factor_to_joint_runtime"]) for row in disagreements]
    print("one-factor successor runs faster: {} of {}".format(sum(ratio < 1 - 1.0e-9 for ratio in ratios), len(ratios)))
    print("  within 1%: {}".format(sum(ratio < 1 - 1.0e-9 and ratio > 0.99 for ratio in ratios)))
    serial = [float(row["one_factor_to_joint_runtime"]) for row in disagreements if row["overlap_rho"] == "1.0"]
    print("overlap 1.0: median {:.3f}, maximum {:.3f}, faster in {} of {}".format(
        statistics.median(serial), max(serial), sum(ratio < 1 - 1.0e-9 for ratio in serial), len(serial)))
    for overlap in ("0.0", "0.5", "1.0", None):
        group = [row for row in ranked if overlap in (None, row["overlap_rho"])]
        print("deadline met after the first target is removed, overlap {}: one-factor {}, joint {} of {}".format(
            overlap or "all",
            sum(row["one_factor_meets_deadline"] == "1" for row in group),
            sum(row["joint_meets_deadline"] == "1" for row in group),
            len(group),
        ))
    changed = sum(row["tie_free_first_100x"] != row["tie_free_first_10x"] for row in ranked)
    print("first target changes with a 100x probe: {}".format(changed))
    records.write_rows("08_ranking_sweep/summary.csv", summary)


if __name__ == "__main__":
    main()
