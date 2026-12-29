import math
from collections import Counter

import population
import records
from inversion import break_even, crossover, rank
from model_agreement import load_estimates
from resource_model import RESOURCE_NAMES, deadline_ratio, physical_space

SHOTS = 10000
ROUND_SEC = 0.4e-6
SMALL_PROTOCOL = {"t_state_sec": 30.0 * ROUND_SEC, "factory_qubits": 2070, "output_error": 1.9e-11}
LARGE_PROTOCOL = {"t_state_sec": 82.5 * ROUND_SEC, "factory_qubits": 30700, "output_error": 2.7e-12}


def variants(estimate):
    qdk_time = float(estimate["factory_runtime_ns"]) * 1.0e-9
    return {
        "composite": {},
        "2070 qubits, 30 rounds": SMALL_PROTOCOL,
        "30700 qubits, 82.5 rounds": LARGE_PROTOCOL,
        "QDK two rounds": {
            "t_state_sec": qdk_time,
            "factory_qubits": float(estimate["factory_qubits"]),
            "output_error": float(estimate["factory_output_error"]),
        },
    }


def main():
    estimates = load_estimates()
    deadlines = population.deadline_table()
    rows = []
    for row in population.eligible_at(SHOTS):
        estimate = estimates["tfim", int(row["sim_qubits"]), int(row["sim_steps"]), SHOTS]
        for name, options in variants(estimate).items():
            options = dict(options)
            output_error = options.pop("output_error", None)
            case = population.record_case(row, SHOTS, deadlines[row["record_id"]], **options)
            ranking = rank(case)
            required = 0.01 / 3 / case.t_states
            rows.append({
                "record_id": row["record_id"],
                "protocol": name,
                "t_state_sec": case.t_state_sec or 15 * case.cycle_sec,
                "factory_qubits": case.factory_qubits,
                "first_target": RESOURCE_NAMES[ranking["first"]],
                "successor": RESOURCE_NAMES[ranking["successor"]],
                "crossover_supply": crossover(case)["supply"],
                "break_even_total_qubits": physical_space(case, break_even(case)["factories"])["total_qubits"],
                "runtime_to_deadline_unbounded": deadline_ratio(case, {"supply": math.inf}),
                "distillation_budget_met": output_error is None or output_error <= required,
            })
    records.write_rows("07_sensitivity/factory_protocol.csv", rows)
    for name in dict.fromkeys(row["protocol"] for row in rows):
        group = [row for row in rows if row["protocol"] == name]
        print("{}: first target {}, successor {}, distillation budget met {}/{}".format(
            name,
            dict(Counter(row["first_target"] for row in group)),
            dict(Counter(row["successor"] for row in group)),
            sum(row["distillation_budget_met"] for row in group),
            len(group),
        ))
        for key in ("t_state_sec", "crossover_supply", "break_even_total_qubits", "runtime_to_deadline_unbounded"):
            records.show("  " + key, [row[key] for row in group])


if __name__ == "__main__":
    main()
