import math
from collections import Counter

import population
import records
from inversion import break_even, crossover, rank
from resource_model import FACTORIES, RESOURCE_NAMES, deadline_ratio, physical_space, runtime, runtime_terms, with_supply

SHOTS = 10000


def diagnose(row, case):
    ranking = rank(case)
    change = crossover(case)
    balance = break_even(case)
    factories = balance["factories"]
    space = physical_space(case, factories)
    return {
        "record_id": row["record_id"],
        "qubits": case.demand.qubits,
        "steps": int(row["sim_steps"]),
        "distance": case.distance,
        "t_per_rotation": case.t_per_rotation,
        "t_states_to_gate_cycles": case.t_states / case.demand.gate_cycles,
        "t_share_of_logical_cycles": case.t_states / (case.t_states + case.demand.gate_cycles),
        "first_target": RESOURCE_NAMES[ranking["first"]],
        "one_factor_successor": RESOURCE_NAMES[ranking["one_factor_successor"]],
        "successor": RESOURCE_NAMES[ranking["successor"]],
        "crossover_supply": change["supply"],
        "crossover_target": RESOURCE_NAMES[change["target"]],
        "crossover_factories": change["factories"],
        "crossover_factories_per_lane": change["factories_per_lane"],
        "break_even_supply": balance["supply"],
        "break_even_factories": factories,
        **space,
        "runtime_to_deadline": deadline_ratio(case),
        "runtime_to_deadline_break_even": deadline_ratio(with_supply(case, factories / FACTORIES)),
        "runtime_to_deadline_unbounded": deadline_ratio(case, {"supply": math.inf}),
        "factory_share": runtime_terms(case)[0] / runtime(case),
    }


def main():
    deadlines = population.deadline_table()
    rows = []
    for row in population.eligible_at(SHOTS):
        case = population.record_case(row, SHOTS, deadlines[row["record_id"]])
        rows.append(diagnose(row, case))
    records.write_rows("06_physical_diagnosis/diagnosis.csv", rows)
    print("{} eligible records at {} shots".format(len(rows), SHOTS))
    for key in ("first_target", "one_factor_successor", "successor", "crossover_target"):
        print("{:<44}{}".format(key, dict(Counter(row[key] for row in rows))))
    for key in rows[0]:
        if isinstance(rows[0][key], (int, float)) and key not in ("qubits", "steps"):
            records.show(key, [row[key] for row in rows])
    met = sum(row["runtime_to_deadline_unbounded"] < 1 for row in rows)
    print("records that reach the native deadline at unbounded supply: {}".format(met))


if __name__ == "__main__":
    main()
