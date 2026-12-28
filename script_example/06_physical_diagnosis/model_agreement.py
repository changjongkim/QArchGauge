import os
from collections import Counter

import paths
import population
import records
from inversion import crossover, rank
from resource_model import FACTORIES, RESOURCE_NAMES

SHOTS = 10000
LANES = 10000


def load_estimates():
    fresh = os.path.join(paths.RESULTS, "06_physical_diagnosis", "qdk_estimates.csv")
    directory = os.path.dirname(fresh) if os.path.exists(fresh) else paths.DATA
    rows = records.read_rows("qdk_estimates.csv", directory)
    return {(row["model"], int(row["qubits"]), int(row["steps"]), int(row["shots"])): row for row in rows}


def first_target(factory, logical):
    supply = (factory + logical) / (factory / 10 + logical)
    cycle = (factory + logical) / (factory + logical / 10)
    return RESOURCE_NAMES["supply" if supply > cycle else "logical"]


def main():
    estimates = load_estimates()
    deadlines = population.deadline_table()
    rows = []
    for row in population.eligible_at(SHOTS):
        estimate = estimates["tfim", int(row["sim_qubits"]), int(row["sim_steps"]), SHOTS]
        factory_time = float(estimate["factory_runtime_ns"]) * 1.0e-9
        circuit_time = float(estimate["circuit_runtime_ns"]) * 1.0e-9
        states = float(estimate["t_states"])
        per_circuit = int(estimate["factories_per_circuit"])
        case = population.record_case(row, SHOTS, deadlines[row["record_id"]])
        substituted = population.record_case(
            row,
            SHOTS,
            deadlines[row["record_id"]],
            distance=int(estimate["distance"]),
            t_per_rotation=int(estimate["t_per_rotation"]),
        )
        change = crossover(substituted)
        rows.append({
            "record_id": row["record_id"],
            "distance": case.distance,
            "qdk_distance": int(estimate["distance"]),
            "t_per_rotation": case.t_per_rotation,
            "qdk_t_per_rotation": int(estimate["t_per_rotation"]),
            "first_target": RESOURCE_NAMES[rank(case)["first"]],
            "qdk_first_target": first_target(
                states * SHOTS * factory_time / FACTORIES, circuit_time * SHOTS / LANES),
            "qdk_factories_per_circuit": per_circuit,
            "qdk_factory_to_circuit_time": float(estimate["factory_runs"]) * factory_time / circuit_time,
            "qdk_first_target_at_qdk_factories": first_target(
                float(estimate["factory_runs"]) * factory_time, circuit_time),
            "crossover_with_qdk_distance_and_t": change["supply"],
            "factories_per_lane_with_qdk_distance_and_t": change["factories_per_lane"],
            "successor_with_qdk_distance_and_t": RESOURCE_NAMES[rank(substituted)["successor"]],
        })
    records.write_rows("06_physical_diagnosis/model_agreement.csv", rows)
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key == "record_id":
            continue
        if isinstance(values[0], str):
            print("{:<44}{}".format(key, dict(Counter(values))))
        else:
            records.show(key, values)


if __name__ == "__main__":
    main()
