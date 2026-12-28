import argparse
import math
import os
import time

import numpy as np
from openfermion import FermionOperator, MolecularData, hermitian_conjugated, jordan_wigner
from openfermionpyscf import run_pyscf
from pyscf import mcscf
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.optimize import minimize

import paths
import records
from transpiled import two_qubit_gates

ATOMS = 8
SPACING_ANGSTROM = 1.4
TOLERANCE_HA = 0.01
REPETITIONS = (1, 2)
RESTARTS = 2
SEED = 17


def h_chain_geometry(atoms, spacing_angstrom):
    return [("H", (0.0, 0.0, spacing_angstrom * index)) for index in range(atoms)]


def qubit_operator_to_sparse_pauli(qubit_operator, qubits):
    pairs = []
    for term, coefficient in qubit_operator.terms.items():
        label = ["I"] * qubits
        for index, pauli in term:
            label[qubits - int(index) - 1] = str(pauli).upper()
        pairs.append(("".join(label), complex(coefficient)))
    return SparsePauliOp.from_list(pairs)


def chemistry_ansatz(qubits, electrons, reps):
    circuit = QuantumCircuit(qubits)
    circuit.x(range(electrons))
    parameters = []
    spatial_orbitals = qubits // 2
    occupied_orbitals = electrons // 2
    for rep in range(reps):
        for occupied in range(occupied_orbitals):
            for virtual in range(occupied_orbitals, spatial_orbitals):
                parameter = Parameter(
                    "r{}_pair{}_{}".format(rep, occupied, virtual)
                )
                excitation = FermionOperator(
                    (
                        (2 * virtual, 1),
                        (2 * virtual + 1, 1),
                        (2 * occupied + 1, 0),
                        (2 * occupied, 0),
                    ),
                    1.0,
                )
                hermitian_generator = 1.0j * (
                    excitation - hermitian_conjugated(excitation)
                )
                pauli_generator = qubit_operator_to_sparse_pauli(
                    jordan_wigner(hermitian_generator), qubits
                )
                parameters.append(parameter)
                circuit.append(
                    PauliEvolutionGate(pauli_generator, time=parameter),
                    range(qubits),
                )
    circuit = transpile(
        circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=1,
        seed_transpiler=17,
    )
    return circuit, parameters


def energy_function(circuit, parameters, hamiltonian):
    evaluations = {"count": 0, "best": float("inf")}

    def evaluate(values):
        bound = circuit.assign_parameters(dict(zip(parameters, values)), inplace=False)
        state = Statevector.from_instruction(bound)
        energy = float(np.real(state.expectation_value(hamiltonian)))
        evaluations["count"] += 1
        evaluations["best"] = min(evaluations["best"], energy)
        return energy

    return evaluate, evaluations


def optimize_ansatz(
    circuit,
    parameters,
    hamiltonian,
    restarts,
    max_evaluations,
    seed,
    warm_start=None,
):
    rng = np.random.default_rng(seed)
    starts = []
    if warm_start is not None:
        initial = np.zeros(len(parameters), dtype=float)
        initial[: len(warm_start)] = warm_start
        starts.append(initial)
    else:
        starts.append(np.zeros(len(parameters), dtype=float))
    while len(starts) < restarts:
        starts.append(rng.normal(0.0, 0.08, size=len(parameters)))

    best = None
    total_evaluations = 0
    started = time.perf_counter()
    for restart, initial in enumerate(starts):
        objective, counter = energy_function(circuit, parameters, hamiltonian)
        result = minimize(
            objective,
            initial,
            method="COBYLA",
            options={
                "maxiter": max_evaluations,
                "rhobeg": 0.20,
                "tol": 1.0e-5,
                "catol": 1.0e-8,
            },
        )
        total_evaluations += counter["count"]
        candidate = {
            "restart": restart,
            "energy_ha": float(result.fun),
            "parameters": [float(value) for value in result.x],
            "evaluations": int(counter["count"]),
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message),
        }
        if best is None or candidate["energy_ha"] < best["energy_ha"]:
            best = candidate
    best["total_evaluations_all_restarts"] = total_evaluations
    best["optimization_wall_sec"] = time.perf_counter() - started
    return best


def commuting_groups(hamiltonian):
    keep = [index for index, label in enumerate(hamiltonian.paulis.to_labels()) if set(label) != {"I"}]
    measured = SparsePauliOp(hamiltonian.paulis[keep], hamiltonian.coeffs[keep])
    return len(measured.group_commuting(qubit_wise=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--active-orbitals", default="2,4,6,8")
    args = parser.parse_args()

    directory = os.path.join(paths.RESULTS, "04_quality_recovery")
    os.makedirs(directory, exist_ok=True)
    molecule = MolecularData(
        geometry=h_chain_geometry(ATOMS, SPACING_ANGSTROM),
        basis="sto-3g",
        multiplicity=1,
        charge=0,
        description="h{}_chain".format(ATOMS),
        filename=os.path.join(directory, "h{}_chain".format(ATOMS)),
    )
    molecule = run_pyscf(molecule, run_scf=True, run_fci=False)
    rows = []
    for orbitals in (int(value) for value in args.active_orbitals.split(",")):
        core = (ATOMS - orbitals) // 2
        electrons = molecule.n_electrons - 2 * core
        qubits = 2 * orbitals
        solver = mcscf.CASCI(molecule._pyscf_data["scf"], orbitals, electrons)
        solver.verbose = 0
        exact = float(solver.kernel()[0])
        operator = jordan_wigner(molecule.get_molecular_hamiltonian(
            occupied_indices=list(range(core)) or None,
            active_indices=list(range(core, core + orbitals)),
        ))
        hamiltonian = qubit_operator_to_sparse_pauli(operator, qubits)
        groups = commuting_groups(hamiltonian)
        warm_start = None
        for repetitions in REPETITIONS:
            circuit, parameters = chemistry_ansatz(qubits, electrons, repetitions)
            evaluations = int(min(220, max(60, math.ceil(2.0 * len(parameters)))))
            best = optimize_ansatz(
                circuit, parameters, hamiltonian, RESTARTS, evaluations,
                SEED + 100 * qubits + repetitions, warm_start=warm_start)
            warm_start = best["parameters"]
            bound = circuit.assign_parameters(dict(zip(parameters, warm_start)), inplace=False)
            bound.measure_all()
            error = best["energy_ha"] - exact
            rows.append({
                "qubits": qubits,
                "ansatz_repetitions": repetitions,
                "parameters": len(parameters),
                "energy_error_ha": error,
                "meets_tolerance": error <= TOLERANCE_HA,
                "measurement_groups": groups,
                **two_qubit_gates(bound, SEED),
            })
            print("{} qubits, {} repetitions: error {:.5f} Ha, {} measurement groups".format(
                qubits, repetitions, error, groups), flush=True)
            records.write_rows("04_quality_recovery/active_space.csv", rows)


if __name__ == "__main__":
    main()
