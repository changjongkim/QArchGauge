from collections import Counter

import numpy as np

import records


def main():
    paired = {row["record_id"]: float(row["native_runtime_sec"]) for row in records.load_corpus("simulation")}
    fastest = {}
    for row in records.read_rows("native_deadline.csv"):
        if row["record_id"] not in fastest or float(row["runtime_sec"]) < float(fastest[row["record_id"]]["runtime_sec"]):
            fastest[row["record_id"]] = row
    rows = [
        {
            "record_id": name,
            "paired_deadline_sec": paired[name],
            "tightened_deadline_sec": float(row["runtime_sec"]),
            "method": row["candidate"],
            "tightening": paired[name] / float(row["runtime_sec"]),
        }
        for name, row in sorted(fastest.items())
    ]
    records.write_rows("07_sensitivity/deadline_tightening.csv", rows)
    print("fastest native method: {}".format(dict(Counter(row["method"] for row in rows))))
    ratios = [row["tightening"] for row in rows]
    records.show("deadline tightening", ratios)
    print("10th and 90th percentiles: {:.2f}, {:.2f}".format(*np.quantile(ratios, [0.1, 0.9])))


if __name__ == "__main__":
    main()
