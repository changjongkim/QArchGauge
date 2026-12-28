from qdk.qiskit import estimate
from qiskit import QuantumCircuit

from circuits import MODELS, initial_mask

QUBIT_MODEL = "qubit_gate_ns_e3"


def trotter_circuit(model, qubits, steps, coupling=0.7, field=0.4, time=0.8):
    terms = MODELS[model]
    step = time / steps
    circuit = QuantumCircuit(qubits)
    mask = initial_mask(model, qubits)
    for qubit in range(qubits):
        if mask >> qubit & 1:
            circuit.x(qubit)
    for _ in range(steps):
        for left in range(qubits - 1):
            for kind in terms["pairs"]:
                pair = {"X": circuit.rxx, "Y": circuit.ryy, "Z": circuit.rzz}[kind]
                pair(2 * terms["coupling"] * coupling * step, left, left + 1)
        single = circuit.rx if terms["axis"] == "X" else circuit.rz
        for qubit in range(qubits):
            single(2 * terms["field"] * field * step, qubit)
    circuit.measure_all()
    return circuit


def estimate_circuit(model, qubits, steps, shots, failure_budget=0.01):
    budget = failure_budget / 3 / shots
    result = estimate(
        trotter_circuit(model, qubits, steps),
        params={
            "qubitParams": {"name": QUBIT_MODEL},
            "errorBudget": {"logical": budget, "tStates": budget, "rotations": budget},
        },
    ).data()
    counts = result["physicalCounts"]
    breakdown = counts["breakdown"]
    factory = result["tfactory"]
    return {
        "model": model,
        "qubits": qubits,
        "steps": steps,
        "shots": shots,
        "distance": result["logicalQubit"]["codeDistance"],
        "t_per_rotation": breakdown["numTsPerRotation"],
        "rotations": result["logicalCounts"]["rotationCount"],
        "t_states": breakdown["numTstates"],
        "circuit_runtime_ns": counts["runtime"],
        "factories_per_circuit": breakdown["numTfactories"],
        "factory_runs": breakdown["numTfactoryRuns"],
        "factory_runtime_ns": factory["runtime"],
        "t_states_per_factory_run": factory["numTstates"],
        "factory_qubits": factory["physicalQubits"],
        "factory_output_error": factory["logicalErrorRate"],
    }
