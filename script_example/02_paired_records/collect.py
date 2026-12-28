import glob
import json
import os

import paths
import records

QUALITY = {
    "ml": ("test_accuracy", "test_accuracy", lambda native, circuit: native - circuit),
    "chemistry": ("ground_energy", "estimated_ground_energy", lambda native, circuit: abs(circuit - native)),
    "optimization": ("best_cut", "expected_cut", lambda native, circuit: 1.0 - circuit / max(1.0, native)),
    "simulation": ("z0_expectation", "z0_expectation", lambda native, circuit: abs(circuit - native)),
}
STRUCTURE = {
    "ml": ("digits_classes", "ml_samples", "ml_features", "ml_depth"),
    "chemistry": ("chem_hamiltonian", "chem_layers", "chem_grid"),
    "optimization": ("opt_graph", "opt_nodes", "opt_grid"),
    "simulation": ("sim_model", "sim_qubits", "sim_steps"),
}


def flatten(path):
    with open(path) as handle:
        result = json.load(handle)
    config = result["config"]
    (workload, record), = result["workloads"].items()
    native, circuit = record["native_path"], record["quantum_path"]
    native_key, circuit_key, gap = QUALITY[workload]
    native_quality, circuit_quality = float(native[native_key]), float(circuit[circuit_key])
    cost = record["break_even_projection"]
    fixture = os.path.basename(config["chem_hamiltonian_json"])
    config["chem_hamiltonian"] = fixture.replace(".json", "") or "h2_2q"
    row = {
        "record_id": os.path.basename(path)[:-len(".json")],
        "workload": workload,
        "seed": config["seed"],
        "quality_metric": record["quality_metric"],
        "native_method": native["selected_model"],
        "native_runtime_sec": native["runtime_sec"],
        "native_quality": native_quality,
        "circuit_quality": circuit_quality,
        "quality_gap": gap(native_quality, circuit_quality),
        "one_qubit_gates": cost["one_qubit_gates"],
        "two_qubit_gates": cost["two_qubit_gates"],
        "measurement_ops": cost["measurement_ops"],
        "circuit_evaluations": cost["circuit_evaluations"],
    }
    for family, names in STRUCTURE.items():
        row.update({name: config[name] if family == workload else "" for name in names})
    return row


def main():
    directory = os.path.join(paths.RESULTS, "02_paired_records")
    rows = [flatten(path) for path in sorted(glob.glob(os.path.join(directory, "records", "*.json")))]
    order = list(records.TOLERANCE)
    rows.sort(key=lambda row: (order.index(row["workload"]), row["record_id"]))
    print(records.write_rows("02_paired_records/corpus.csv", rows), len(rows))


if __name__ == "__main__":
    main()
