import math
from collections import Counter

import population
import records
from inversion import break_even, rank
from resource_model import FACTORIES, RESOURCE_NAMES, deadline_ratio, physical_space, with_supply

SHOTS = 10000


def main():
    deadlines = population.deadline_table()
    rows = []
    for name, replicated in (("temporal reuse", False), ("physical replication", True)):
        group = []
        for row in population.eligible_at(SHOTS):
            case = population.record_case(row, SHOTS, deadlines[row["record_id"]], replicated=replicated)
            balance = break_even(case)
            factories = balance["factories"]
            group.append({
                "record_id": row["record_id"],
                "lanes": name,
                "first_target": RESOURCE_NAMES[rank(case)["first"]],
                "break_even_supply": balance["supply"],
                "runtime_to_deadline_break_even": deadline_ratio(with_supply(case, factories / FACTORIES)),
                "break_even_total_qubits": physical_space(case, factories)["total_qubits"],
                "runtime_to_deadline_unbounded": deadline_ratio(case, {"supply": math.inf}),
            })
        rows += group
        met = sum(row["runtime_to_deadline_unbounded"] < 1 for row in group)
        print("{}: first target {}, deadline met {}/{}".format(
            name, dict(Counter(row["first_target"] for row in group)), met, len(group)))
        for key in list(group[0])[3:]:
            records.show("  " + key, [row[key] for row in group])
    records.write_rows("07_sensitivity/lane_realization.csv", rows)


if __name__ == "__main__":
    main()
