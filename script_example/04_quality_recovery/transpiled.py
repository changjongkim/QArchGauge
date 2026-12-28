from qiskit import transpile
from qiskit.transpiler import CouplingMap


def topologies(qubits):
    return {
        "all_to_all": CouplingMap.from_full(qubits, bidirectional=True),
        "grid": CouplingMap.from_grid(2, qubits // 2, bidirectional=True),
        "line": CouplingMap.from_line(qubits, bidirectional=True),
    }


def two_qubit_gates(circuit, seed):
    return {
        name: int(transpile(
            circuit,
            basis_gates=["rz", "sx", "x", "cx"],
            coupling_map=coupling,
            optimization_level=3,
            seed_transpiler=seed,
        ).count_ops().get("cx", 0))
        for name, coupling in topologies(circuit.num_qubits).items()
    }
