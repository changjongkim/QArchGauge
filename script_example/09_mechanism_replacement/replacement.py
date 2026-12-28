from collections import Counter
from dataclasses import replace

import records
from inversion import rank
from mechanism import mechanism_cases
from point_sam import core_cells, movement_cycles, trotter_operands
from resource_model import RESOURCE_NAMES, RESOURCES, deadline_ratio, runtime

SUPPLY = 50000.0
TARGETS = RESOURCES + ("movement",)
NAMES = {**RESOURCE_NAMES, "movement": "data movement"}


def target(case):
    if deadline_ratio(case) < 1:
        return "native deadline met"
    return NAMES[rank(case, resources=TARGETS)["first"]]


def main():
    rows = []
    for name, case in mechanism_cases(SUPPLY):
        qubits = case.demand.qubits
        steps = int(name.split(", ")[1].split()[0])
        operands = trotter_operands(qubits, steps)
        cells = core_cells(qubits)
        row = {
            "record": name,
            "shots": int(case.demand.shots),
            "core_cells_saved": cells["conventional"] - cells["point_sam"],
            "runtime_to_deadline": deadline_ratio(case),
            "first_target": target(case),
        }
        for bound, local_only in (("lower", True), ("upper", False)):
            cycles = movement_cycles(operands, qubits, local_only)
            seconds = cycles * case.cycle_sec * case.demand.shots / case.data_blocks
            moved = replace(case, movement_sec=seconds)
            row["runtime_increase_" + bound] = runtime(moved) / runtime(case)
            row["runtime_to_deadline_" + bound] = deadline_ratio(moved)
            row["first_target_" + bound] = target(moved)
        rows.append(row)
    records.write_rows("09_mechanism_replacement/replacement.csv", rows)
    print("{} records, shots {}".format(len(rows), dict(Counter(row["shots"] for row in rows))))
    records.show("core cells saved", [row["core_cells_saved"] for row in rows])
    records.show("runtime increase, lower bound", [row["runtime_increase_lower"] for row in rows])
    records.show("runtime increase, upper bound", [row["runtime_increase_upper"] for row in rows])
    for key in ("first_target", "first_target_lower", "first_target_upper"):
        print("{:<44}{}".format(key, dict(Counter(row[key] for row in rows))))


if __name__ == "__main__":
    main()
