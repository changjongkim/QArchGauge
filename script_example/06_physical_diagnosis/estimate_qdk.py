import circuits
import population
import records
from qdk_model import estimate_circuit

HEISENBERG = tuple(
    (qubits, steps)
    for qubits in (4, 5, 6, 7)
    for steps in (8, 16, 32, 64)
)


def noiseless_error(model, qubits, steps):
    value = circuits.z_expectation(circuits.run(circuits.trotter_circuit(model, qubits, steps), qubits))
    return abs(value - circuits.z_expectation(circuits.exact_state(model, qubits)))


def selected_circuits():
    for shots in (10000, 100000):
        structures = {(int(row["sim_qubits"]), int(row["sim_steps"])) for row in population.eligible_at(shots)}
        for qubits, steps in sorted(structures):
            yield "tfim", qubits, steps, shots
    for qubits, steps in HEISENBERG:
        if noiseless_error("heisenberg", qubits, steps) <= records.TOLERANCE["simulation"]:
            yield "heisenberg", qubits, steps, 100000


def main():
    rows = []
    for model, qubits, steps, shots in selected_circuits():
        rows.append(estimate_circuit(model, qubits, steps, shots))
        print("{} {} qubits, {} steps, {} shots: distance {}, {} T states per rotation".format(
            model, qubits, steps, shots, rows[-1]["distance"], rows[-1]["t_per_rotation"]))
    records.write_rows("06_physical_diagnosis/qdk_estimates.csv", rows)


if __name__ == "__main__":
    main()
