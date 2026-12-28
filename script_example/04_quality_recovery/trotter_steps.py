import argparse

import numpy as np

import records
from wide_tfim import exact_krylov, trotter_numpy

COUPLING = -1.0
FIELD = -0.7
SIM_TIME = 1.0
STEPS = (4, 8, 16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qubits", default="10,12,14,16,18,20")
    args = parser.parse_args()
    rows = []
    for qubits in (int(value) for value in args.qubits.split(",")):
        exact, _ = exact_krylov(qubits, COUPLING, FIELD, SIM_TIME)
        for steps in STEPS:
            state, _ = trotter_numpy(qubits, steps, COUPLING, FIELD, SIM_TIME)
            rows.append({
                "qubits": qubits,
                "steps": steps,
                "nearest_neighbor_gates": (qubits - 1) * steps,
                "fidelity": float(abs(np.vdot(exact, state)) ** 2),
            })
            print("{qubits} qubits, {steps} steps: fidelity {fidelity:.4f}, {nearest_neighbor_gates} gates".format(**rows[-1]))
    records.write_rows("04_quality_recovery/trotter_steps.csv", rows)


if __name__ == "__main__":
    main()
