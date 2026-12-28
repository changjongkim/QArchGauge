import math
from collections import Counter

import circuits
import quality
import records
from inversion import crossover, rank
from model_agreement import first_target, load_estimates
from resource_model import FACTORIES, RESOURCE_NAMES, build_case, circuit_demand, reliability

MODELS = {"heisenberg": (8, 16, 32, 64), "xy": (8, 16, 32, 64)}
QUBITS = (4, 5, 6, 7)
SEEDS = (17, 23, 31, 43)
SHOTS = (10000, 100000)
TOLERANCE = 0.01
TIE = 1.01
LANES = 10000


def with_ties(gains):
    best = max(gains.values())
    return " = ".join(RESOURCE_NAMES[name] for name in gains if best / gains[name] < TIE)


def qdk_first_target(estimate, shots):
    factory_time = float(estimate["factory_runtime_ns"]) * 1.0e-9
    circuit_time = float(estimate["circuit_runtime_ns"]) * 1.0e-9
    return first_target(
        float(estimate["t_states"]) * shots * factory_time / FACTORIES, circuit_time * shots / LANES)


def evaluate(model, qubits, steps, estimates):
    gates = circuits.trotter_circuit(model, qubits, steps)
    counts = circuits.gate_counts(gates)
    circuit_value = circuits.z_expectation(circuits.run(gates, qubits))
    exact_value = circuits.z_expectation(circuits.exact_state(model, qubits))
    noiseless = abs(circuit_value - exact_value)
    rows = []
    for seed in SEEDS:
        name = "extra_sim_{}_{}q_{}steps_seed{}".format(model, qubits, steps, seed)
        for shots in SHOTS:
            evidence = quality.finite_shot(
                quality.population_generator(name, shots), shots, exact_value, circuit_value, TOLERANCE)
            status = evidence["classification"]
            if noiseless > TOLERANCE and status == "eligible":
                status = "failed"
            row = {
                "model": model,
                "qubits": qubits,
                "steps": steps,
                "seed": seed,
                "shots": shots,
                "noiseless_error": noiseless,
                "classification": status,
                **counts,
            }
            if status == "eligible":
                demand = circuit_demand(
                    qubits, counts["one_qubit"], counts["two_qubit"], counts["rotations"], qubits, shots)
                case = build_case(demand, reliability(demand), math.inf)
                ranking = rank(case)
                change = crossover(case)
                row.update({
                    "distance": case.distance,
                    "t_per_rotation": case.t_per_rotation,
                    "first_target": with_ties(ranking["gain"]),
                    "successor": with_ties(ranking["gain_after_first"]),
                    "crossover_supply": change["supply"],
                    "crossover_factories_per_lane": change["factories_per_lane"],
                })
                estimate = estimates.get((model, qubits, steps, shots))
                if estimate:
                    row["qdk_first_target"] = qdk_first_target(estimate, shots)
            rows.append(row)
    return rows


def main():
    estimates = load_estimates()
    rows = []
    for model, step_counts in MODELS.items():
        group = [row for qubits in QUBITS for steps in step_counts for row in evaluate(model, qubits, steps, estimates)]
        rows += group
        for shots in SHOTS:
            cell = [row for row in group if row["shots"] == shots]
            eligible = [row for row in cell if row["classification"] == "eligible"]
            print("{}, {} shots: noiseless pass {}/{}, {}".format(
                model,
                shots,
                sum(row["noiseless_error"] <= TOLERANCE for row in cell),
                len(cell),
                dict(Counter(row["classification"] for row in cell)),
            ))
            if eligible:
                print("  circuits with an eligible record: {}".format(
                    len({(row["qubits"], row["steps"]) for row in eligible})))
                print("  first target {}".format(dict(Counter(row["first_target"] for row in eligible))))
                print("  first target with QDK {}".format(
                    dict(Counter(row.get("qdk_first_target", "no estimate") for row in eligible))))
                print("  successor {}".format(dict(Counter(row["successor"] for row in eligible))))
                for key in ("distance", "crossover_supply", "crossover_factories_per_lane"):
                    records.show("  " + key, [row[key] for row in eligible])
    fields = {key: "" for row in rows for key in row}
    records.write_rows("10_hamiltonians/hamiltonians.csv", [{**fields, **row} for row in rows])


if __name__ == "__main__":
    main()
