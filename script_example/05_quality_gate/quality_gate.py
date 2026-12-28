from collections import Counter

import population
import records

SHOTS = (1000, 10000, 100000)


def noiseless():
    rows = []
    for workload in records.TOLERANCE:
        corpus = records.load_corpus(workload)
        passed = sum(records.noiseless_pass(row) for row in corpus)
        rows.append({"workload": workload, "records": len(corpus), "passed": passed})
        print("{:<14}{:>5} of {:>5} pass without shot noise".format(workload, passed, len(corpus)))
    return rows


def finite_shot():
    rows = []
    for shots in SHOTS:
        evidence = population.evidence_at(shots)
        for row, result in evidence:
            result = {key: value for key, value in result.items() if key != "gaps"}
            rows.append({"record_id": row["record_id"], **result})
        counts = Counter(result["classification"] for _, result in evidence)
        print("{:>7} shots: {}".format(shots, dict(counts)))
        records.show("  analytic pass probability", [result["analytic_pass_probability"] for _, result in evidence])
    return rows


if __name__ == "__main__":
    records.write_rows("05_quality_gate/noiseless.csv", noiseless())
    records.write_rows("05_quality_gate/finite_shot.csv", finite_shot())
