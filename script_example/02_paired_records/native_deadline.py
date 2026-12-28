import argparse
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import population
import records

COUPLING = 0.7
FIELD = 0.4
SIM_TIME = 0.8
TOLERANCE = 1.0e-8
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)


def kron_pauli(n_qubits, operators):
    by_qubit = dict(operators)
    result = np.array([[1.0 + 0.0j]])
    for qubit in reversed(range(n_qubits)):
        result = np.kron(result, by_qubit.get(qubit, I2))
    return result


def tfim_hamiltonian(n_qubits, coupling, field):
    dim = 1 << n_qubits
    hamiltonian = np.zeros((dim, dim), dtype=np.complex128)
    for qubit in range(n_qubits - 1):
        hamiltonian += coupling * kron_pauli(
            n_qubits, [(qubit, Z), (qubit + 1, Z)]
        )
    for qubit in range(n_qubits):
        hamiltonian += field * kron_pauli(n_qubits, [(qubit, X)])
    return hamiltonian


def initial_state(n_qubits, mode, model):
    state = np.zeros(1 << n_qubits, dtype=np.complex128)
    mask = 0
    if mode == "neel" or (mode == "auto" and model == "heisenberg"):
        for qubit in range(n_qubits):
            if qubit % 2 == 1:
                mask |= 1 << qubit
    elif mode not in ("zero", "auto"):
        raise ValueError("unsupported initial state: {}".format(mode))
    state[mask] = 1.0
    return state


def z0_diagonal(n_qubits):
    indices = np.arange(1 << n_qubits, dtype=np.uint64)
    return np.where((indices & 1) == 0, 1.0, -1.0)


def observable(state, zdiag):
    return float(np.real(np.vdot(state, zdiag * state)))


def cpu_dense_once(hamiltonian, state, zdiag, sim_time):
    start = time.perf_counter()
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    evolved = eigenvectors @ (
        np.exp(-1.0j * eigenvalues * sim_time)
        * (eigenvectors.conj().T @ state)
    )
    value = observable(evolved, zdiag)
    return time.perf_counter() - start, value


def cpu_sparse_once(hamiltonian, state, zdiag, sim_time):
    start = time.perf_counter()
    sparse = sp.csr_matrix(hamiltonian)
    evolved = spla.expm_multiply((-1.0j * sim_time) * sparse, state)
    value = observable(evolved, zdiag)
    return time.perf_counter() - start, value


def gpu_dense_once(cp, hamiltonian, state, zdiag, sim_time):
    cp.cuda.get_current_stream().synchronize()
    start = time.perf_counter()
    gpu_h = cp.asarray(hamiltonian)
    gpu_state = cp.asarray(state)
    gpu_zdiag = cp.asarray(zdiag)
    eigenvalues, eigenvectors = cp.linalg.eigh(gpu_h)
    evolved = eigenvectors @ (
        cp.exp(-1.0j * eigenvalues * sim_time)
        * (eigenvectors.conj().T @ gpu_state)
    )
    gpu_value = cp.real(cp.vdot(evolved, gpu_zdiag * evolved))
    value = float(cp.asnumpy(gpu_value))
    cp.cuda.get_current_stream().synchronize()
    return time.perf_counter() - start, value


def load_cupy():
    import cupy as cp

    if cp.cuda.runtime.getDeviceCount() < 1:
        raise SystemExit("no CUDA device")
    return cp


def measure(solve, warmups, runs, reference):
    for _ in range(warmups):
        solve()
    samples = [solve() for _ in range(runs)]
    error = max(abs(value - reference) for _, value in samples)
    if error > TOLERANCE:
        return None
    return np.quantile([elapsed for elapsed, _ in samples], [0.5, 0.1, 0.9])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=int, default=10000)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args()

    cp = None if args.skip_gpu else load_cupy()
    rows = []
    for row in population.eligible_at(args.shots):
        qubits = int(row["sim_qubits"])
        hamiltonian = tfim_hamiltonian(qubits, COUPLING, FIELD)
        state = initial_state(qubits, "zero", "tfim")
        zdiag = z0_diagonal(qubits)
        problem = (hamiltonian, state, zdiag, SIM_TIME)
        reference = cpu_dense_once(*problem)[1]
        if abs(reference - float(row["native_quality"])) > TOLERANCE:
            raise RuntimeError("reference differs from the paired record: {}".format(row["record_id"]))
        solvers = {
            "cpu_dense_numpy": lambda: cpu_dense_once(*problem),
            "cpu_sparse_krylov_scipy": lambda: cpu_sparse_once(*problem),
        }
        if cp is not None:
            solvers["gpu_dense_cupy_end_to_end"] = lambda: gpu_dense_once(cp, *problem)
        for name, solve in solvers.items():
            timing = measure(solve, args.warmups, args.runs, reference)
            if timing is None:
                continue
            rows.append({
                "record_id": row["record_id"],
                "candidate": name,
                "measurement": "repeated after warmup",
                "runs": args.runs,
                "runtime_sec": float(timing[0]),
                "p10_sec": float(timing[1]),
                "p90_sec": float(timing[2]),
            })
            print("{:<44}{:<28}{:.6e} s".format(row["record_id"], name, timing[0]))
    print(records.write_rows("02_paired_records/native_deadline.csv", rows))


if __name__ == "__main__":
    main()
