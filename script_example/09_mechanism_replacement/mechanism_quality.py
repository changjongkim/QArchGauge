import argparse

import numpy as np

import records
from wide_tfim import exact_krylov, trotter_cupy, trotter_numpy, z0_expectation

COUPLING = 0.7
FIELD = 0.4
SIM_TIME = 0.8


def parse_integers(text):
    return [int(value) for value in text.split(",")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qubits", type=parse_integers, default=[10, 12, 14, 16, 18, 20])
    parser.add_argument("--steps", type=parse_integers, default=[8, 16, 32, 64])
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args()

    cp = None
    if not args.skip_gpu:
        import cupy as cp
    rows = []
    for qubits in args.qubits:
        exact, native_runtime = exact_krylov(qubits, COUPLING, FIELD, SIM_TIME)
        if abs(float(np.vdot(exact, exact).real) - 1.0) > 1.0e-9:
            raise RuntimeError("native state is not normalized: {} qubits".format(qubits))
        for steps in args.steps:
            problem = (qubits, steps, COUPLING, FIELD, SIM_TIME)
            state, _ = trotter_numpy(*problem) if cp is None else trotter_cupy(cp, *problem)
            rows.append({
                "qubits": qubits,
                "steps": steps,
                "native_runtime_sec": native_runtime,
                "native_quality": z0_expectation(exact),
                "circuit_quality": z0_expectation(state),
                "state_infidelity": 1.0 - float(abs(np.vdot(exact, state)) ** 2),
                "one_qubit_rotations": qubits * steps,
                "zz_rotations": (qubits - 1) * steps,
            })
            print("{} qubits, {} steps: observable error {:.3e}".format(
                qubits, steps, abs(rows[-1]["circuit_quality"] - rows[-1]["native_quality"])))
    print(records.write_rows("09_mechanism_replacement/mechanism_records.csv", rows))


if __name__ == "__main__":
    main()
