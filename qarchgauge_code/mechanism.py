import quality
import records
from resource_model import build_case, circuit_demand, reliability

SHOTS = (10000, 100000)


def load_mechanism_records():
    return records.read_rows("mechanism_records.csv")


def first_eligible_shots(row):
    qubits, steps = int(row["qubits"]), int(row["steps"])
    for shots in SHOTS:
        evidence = quality.finite_shot(
            quality.mechanism_generator(qubits, steps, shots),
            shots,
            float(row["native_quality"]),
            float(row["circuit_quality"]),
            records.TOLERANCE["simulation"],
        )
        if evidence["classification"] == "eligible":
            return shots
    return None


def mechanism_cases(supply):
    cases = []
    for row in load_mechanism_records():
        shots = first_eligible_shots(row)
        if shots is None:
            continue
        qubits, steps = int(row["qubits"]), int(row["steps"])
        pairs, singles = int(row["zz_rotations"]), int(row["one_qubit_rotations"])
        demand = circuit_demand(qubits, pairs + singles, 2 * pairs, pairs + singles, qubits, shots)
        case = build_case(demand, reliability(demand), float(row["native_runtime_sec"]), supply=supply)
        cases.append(("{} qubits, {} steps".format(qubits, steps), case))
    return cases
