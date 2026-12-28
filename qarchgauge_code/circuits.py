import math

import numpy as np

IDENTITY = np.eye(2, dtype=complex)
PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
HADAMARD = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
MODELS = {
    "tfim": {"coupling": 1, "pairs": "Z", "field": 1, "axis": "X", "initial": "zero"},
    "heisenberg": {"coupling": -1, "pairs": "XYZ", "field": -1, "axis": "X", "initial": "neel"},
    "heisenberg_z_field": {"coupling": 1, "pairs": "XYZ", "field": 1, "axis": "Z", "initial": "neel"},
    "xy": {"coupling": -1, "pairs": "XY", "field": -1, "axis": "Z", "initial": "neel"},
}


def rx(angle):
    return math.cos(angle / 2) * IDENTITY - 1j * math.sin(angle / 2) * PAULI["X"]


def rz(angle):
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])


BASIS_CHANGE = {
    "X": (HADAMARD, HADAMARD),
    "Y": (rx(math.pi / 2), rx(-math.pi / 2)),
}


def initial_mask(model, qubits):
    if MODELS[model]["initial"] == "zero":
        return 0
    return sum(1 << qubit for qubit in range(1, qubits, 2))


def pair_rotation(kind, angle, left, right):
    before, after = BASIS_CHANGE.get(kind, (None, None))
    gates = []
    if before is not None:
        gates += [("gate", before, left), ("gate", before, right)]
    gates += [("cnot", left, right), ("rotation", rz(angle), right), ("cnot", left, right)]
    if after is not None:
        gates += [("gate", after, left), ("gate", after, right)]
    return gates


def trotter_circuit(model, qubits, steps, coupling=0.7, field=0.4, time=0.8):
    terms = MODELS[model]
    step = time / steps
    pair_angle = 2 * terms["coupling"] * coupling * step
    field_angle = 2 * terms["field"] * field * step
    field_gate = rx(field_angle) if terms["axis"] == "X" else rz(field_angle)
    mask = initial_mask(model, qubits)
    gates = [("gate", PAULI["X"], qubit) for qubit in range(qubits) if mask >> qubit & 1]
    for _ in range(steps):
        for left in range(qubits - 1):
            for kind in terms["pairs"]:
                gates += pair_rotation(kind, pair_angle, left, left + 1)
        gates += [("rotation", field_gate, qubit) for qubit in range(qubits)]
    return gates


def gate_counts(gates):
    kinds = [gate[0] for gate in gates]
    return {
        "one_qubit": kinds.count("gate") + kinds.count("rotation"),
        "two_qubit": kinds.count("cnot"),
        "rotations": kinds.count("rotation"),
    }


def run(gates, qubits):
    state = np.zeros(1 << qubits, dtype=complex)
    state[0] = 1
    index = np.arange(1 << qubits)
    for kind, first, second in gates:
        if kind == "cnot":
            state = state[np.where(index >> first & 1, index ^ (1 << second), index)]
        else:
            blocks = state.reshape(-1, 2, 1 << second)
            state = np.einsum("ij,ajb->aib", first, blocks).reshape(-1)
    return state


def z_expectation(state):
    return float((np.abs(state) ** 2) @ np.where(np.arange(state.size) & 1, -1.0, 1.0))


def operator(qubits, factors):
    matrix = np.eye(1, dtype=complex)
    for qubit in reversed(range(qubits)):
        matrix = np.kron(matrix, factors.get(qubit, IDENTITY))
    return matrix


def hamiltonian(model, qubits, coupling=0.7, field=0.4):
    terms = MODELS[model]
    matrix = np.zeros((1 << qubits, 1 << qubits), dtype=complex)
    for left in range(qubits - 1):
        for kind in terms["pairs"]:
            pair = operator(qubits, {left: PAULI[kind], left + 1: PAULI[kind]})
            matrix += terms["coupling"] * coupling * pair
    for qubit in range(qubits):
        matrix += terms["field"] * field * operator(qubits, {qubit: PAULI[terms["axis"]]})
    return matrix


def exact_state(model, qubits, coupling=0.7, field=0.4, time=0.8):
    values, vectors = np.linalg.eigh(hamiltonian(model, qubits, coupling, field))
    state = np.zeros(1 << qubits, dtype=complex)
    state[initial_mask(model, qubits)] = 1
    return vectors @ (np.exp(-1j * values * time) * (vectors.conj().T @ state))
