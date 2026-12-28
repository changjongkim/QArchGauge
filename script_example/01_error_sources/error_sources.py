import numpy as np
from scipy.sparse.linalg import expm_multiply

import circuits
import records
from quality import mechanism_generator

TOLERANCE = 0.01
REPETITIONS = 200
STEPS = (2, 4, 8, 16, 32)
SHOTS = (100, 1000, 10000, 100000)
CASES = (("tfim", 6), ("tfim", 10), ("heisenberg_z_field", 7), ("heisenberg_z_field", 11))


def exact_value(model, qubits):
    initial = np.zeros(1 << qubits, dtype=complex)
    initial[circuits.initial_mask(model, qubits)] = 1
    state = expm_multiply(-0.8j * circuits.hamiltonian(model, qubits), initial)
    return circuits.z_expectation(state)


def main():
    rows = []
    for model, qubits in CASES:
        exact = exact_value(model, qubits)
        for steps in STEPS:
            gates = circuits.trotter_circuit(model, qubits, steps)
            value = circuits.z_expectation(circuits.run(gates, qubits))
            row = {
                "model": model,
                "qubits": qubits,
                "steps": steps,
                "two_qubit_gates": circuits.gate_counts(gates)["two_qubit"],
                "algorithmic_error": abs(value - exact),
            }
            plus = min(1.0, max(0.0, (value + 1.0) / 2.0))
            for shots in SHOTS:
                sampled = 2.0 * mechanism_generator(qubits, steps, shots).binomial(shots, plus, size=REPETITIONS) / shots - 1.0
                gaps = np.abs(sampled - exact)
                rows.append({
                    **row,
                    "shots": shots,
                    "median_error": float(np.median(gaps)),
                    "p5_error": float(np.quantile(gaps, 0.05)),
                    "p95_error": float(np.quantile(gaps, 0.95)),
                })
            print("{:<20}{:>3} qubits{:>4} steps: algorithmic error {:.6f}, median error {}".format(
                model, qubits, steps, row["algorithmic_error"],
                " ".join("{:.6f}".format(item["median_error"]) for item in rows[-len(SHOTS):])))
    records.write_rows("01_error_sources/error_sources.csv", rows)


if __name__ == "__main__":
    main()
