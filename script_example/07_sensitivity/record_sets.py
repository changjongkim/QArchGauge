import math
from collections import Counter

import population
import records
from inversion import crossover, rank
from mechanism import mechanism_cases
from resource_model import RESOURCE_NAMES, deadline_ratio


def successor_margin(ranking):
    best, second = sorted(ranking["gain_after_first"].values(), reverse=True)[:2]
    return best / second - 1


def report(name, labelled_cases):
    rows = []
    for label, case in labelled_cases:
        ranking = rank(case)
        rows.append({
            "record_set": name,
            "record": label,
            "first_target": RESOURCE_NAMES[ranking["first"]],
            "successor": RESOURCE_NAMES[ranking["successor"]],
            "successor_margin": successor_margin(ranking),
            "crossover_supply": crossover(case)["supply"],
            "runtime_to_deadline_unbounded": deadline_ratio(case, {"supply": math.inf}),
        })
    print("{}: {} records".format(name, len(rows)))
    print("  first target {}".format(dict(Counter(row["first_target"] for row in rows))))
    print("  successor {}".format(dict(Counter(row["successor"] for row in rows))))
    records.show("  successor gain over the next resource", [row["successor_margin"] for row in rows], "{:.2%}")
    records.show("  crossover supply", [row["crossover_supply"] for row in rows])
    return rows


def population_cases(shots, target=0.9):
    deadlines = population.deadline_table()
    return [
        (row["record_id"], population.record_case(row, shots, deadlines[row["record_id"]]))
        for row in population.eligible_at(shots, target)
    ]


def main():
    rows = []
    for target in (0.95, 0.9, 0.85, 0.8):
        cases = population_cases(10000, target)
        if cases:
            rows += report("pass probability {} at 10000 shots".format(target), cases)
        else:
            print("pass probability {} at 10000 shots: 0 records".format(target))
    rows += report("100000 shots", population_cases(100000))
    rows += report("10-20 qubits", [(name, case) for name, case in mechanism_cases(supply=1.0)])
    records.write_rows("07_sensitivity/record_sets.csv", rows)


if __name__ == "__main__":
    main()
