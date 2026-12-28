import argparse
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import Bounds, minimize

import records
from maxcut import make_graph, optimize_p1
from transpiled import two_qubit_gates

DEPTHS = (1, 2, 3, 4, 5)
CASES = tuple((qubits, seed) for qubits in (10, 14, 18) for seed in (17, 31, 43)) + ((20, 17),)
RESTARTS = 2
BASE_EVALUATIONS = 60


def cut_values(qubits, edges):
    states = np.arange(1 << qubits, dtype=np.uint32)
    values = np.zeros(1 << qubits, dtype=np.float64)
    for left, right, weight in edges:
        values += weight * (((states >> left) ^ (states >> right)) & 1)
    return values


def qaoa_state(costs, qubits, betas, gammas):
    state = np.full(
        len(costs), 1.0 / math.sqrt(len(costs)), dtype=np.complex128
    )
    for beta, gamma in zip(betas, gammas):
        state *= np.exp(-1.0j * gamma * costs)
        cosine = math.cos(beta)
        sine = -1.0j * math.sin(beta)
        for qubit in range(qubits):
            stride = 1 << qubit
            view = state.reshape(-1, 2 * stride)
            low = view[:, :stride].copy()
            high = view[:, stride:].copy()
            view[:, :stride] = cosine * low + sine * high
            view[:, stride:] = sine * low + cosine * high
    return state


def normalize_parameters(values, depth, gamma_limit):
    values = np.asarray(values, dtype=float)
    betas = ((values[:depth] + math.pi / 2.0) % math.pi) - math.pi / 2.0
    gammas = np.clip(values[depth:], 0.0, gamma_limit)
    return betas, gammas


def expectation(costs, qubits, values, depth, gamma_limit):
    betas, gammas = normalize_parameters(values, depth, gamma_limit)
    state = qaoa_state(costs, qubits, betas, gammas)
    return float(np.dot(np.abs(state) ** 2, costs))


def interpolate_parameters(previous_betas, previous_gammas, new_depth):
    old_axis = np.linspace(0.0, 1.0, len(previous_betas))
    new_axis = np.linspace(0.0, 1.0, new_depth)
    return np.concatenate(
        [
            np.interp(new_axis, old_axis, previous_betas),
            np.interp(new_axis, old_axis, previous_gammas),
        ]
    )


def optimize_deeper(
    costs,
    qubits,
    previous_betas,
    previous_gammas,
    depth,
    gamma_limit,
    restarts,
    max_evaluations,
    seed,
):
    append_zero = np.concatenate(
        [previous_betas, [0.0], previous_gammas, [0.0]]
    )
    starts = [append_zero, interpolate_parameters(previous_betas, previous_gammas, depth)]
    rng = np.random.default_rng(seed)
    while len(starts) < restarts:
        starts.append(
            append_zero + rng.normal(0.0, 0.08, size=2 * depth)
        )

    lower = np.concatenate(
        [np.full(depth, -math.pi / 2.0), np.zeros(depth)]
    )
    upper = np.concatenate(
        [np.full(depth, math.pi / 2.0), np.full(depth, gamma_limit)]
    )
    bounds = Bounds(lower, upper)
    baseline_value = expectation(costs, qubits, append_zero, depth, gamma_limit)
    best = {
        "objective": baseline_value,
        "parameters": append_zero,
        "restart": "append_zero_baseline",
        "success": True,
        "message": "exactly preserves the selected p-1 state",
    }
    total_evaluations = 1
    started = time.perf_counter()
    for restart, initial in enumerate(starts[:restarts]):
        evaluations = {"count": 0}

        def objective(values):
            evaluations["count"] += 1
            return -expectation(costs, qubits, values, depth, gamma_limit)

        result = minimize(
            objective,
            np.clip(initial, lower, upper),
            method="COBYLA",
            bounds=bounds,
            options={
                "maxiter": max_evaluations,
                "rhobeg": 0.18,
                "tol": 1.0e-5,
                "catol": 1.0e-8,
            },
        )
        total_evaluations += evaluations["count"]
        value = -float(result.fun)
        if value > best["objective"]:
            best = {
                "objective": value,
                "parameters": np.asarray(result.x, dtype=float),
                "restart": restart,
                "success": bool(result.success),
                "message": str(result.message),
            }
    betas, gammas = normalize_parameters(
        best["parameters"], depth, gamma_limit
    )
    return {
        "expected_cut": float(best["objective"]),
        "betas": [float(value) for value in betas],
        "gammas": [float(value) for value in gammas],
        "selected_restart": best["restart"],
        "optimizer_success": bool(best["success"]),
        "optimizer_message": str(best["message"]),
        "parameter_evaluations_all_restarts": total_evaluations,
        "max_evaluations_per_restart": max_evaluations,
        "optimization_wall_sec": time.perf_counter() - started,
        "append_zero_baseline_cut": baseline_value,
    }


def qaoa_circuit(qubits, edges, betas, gammas):
    circuit = QuantumCircuit(qubits)
    circuit.h(range(qubits))
    for beta, gamma in zip(betas, gammas):
        for left, right, weight in edges:
            circuit.rzz(-gamma * weight, left, right)
        circuit.rx(2.0 * beta, range(qubits))
    circuit.measure_all()
    return circuit


def run_case(case, depths=DEPTHS):
    qubits, seed = case
    edges = make_graph(qubits, min(0.5, 2.4 / qubits), seed)
    costs = cut_values(qubits, edges)
    optimum = float(np.max(costs))
    gamma_limit = 2.0 * math.pi / max(weight for _, _, weight in edges)
    rows = []
    betas = gammas = None
    for depth in depths:
        if depth == 1:
            _, beta, gamma, _ = optimize_p1(qubits, edges)
            betas, gammas = [beta], [gamma]
        else:
            best = optimize_deeper(
                costs, qubits, np.asarray(betas), np.asarray(gammas), depth, gamma_limit,
                RESTARTS, BASE_EVALUATIONS + 12 * depth, seed + 1000 * depth)
            betas, gammas = best["betas"], best["gammas"]
        state = qaoa_state(costs, qubits, betas, gammas)
        circuit = qaoa_circuit(qubits, edges, betas, gammas)
        rows.append({
            "qubits": qubits,
            "seed": seed,
            "depth": depth,
            "approximation_ratio": float(np.dot(np.abs(state) ** 2, costs)) / optimum,
            **two_qubit_gates(circuit, seed),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for group in pool.map(run_case, CASES) for row in group]
    records.write_rows("04_quality_recovery/qaoa_depth.csv", rows)
    for depth in DEPTHS:
        group = [row for row in rows if row["depth"] == depth and row["qubits"] < 20]
        print("p={}: median approximation ratio {:.3f}, median two-qubit gates {:.0f}".format(
            depth,
            statistics.median(row["approximation_ratio"] for row in group),
            statistics.median(row["all_to_all"] for row in group),
        ))


if __name__ == "__main__":
    main()
