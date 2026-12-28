import argparse
import os
import subprocess
import sys

import paths

SEEDS = (17, 23, 31, 43)
REPEATS = 4
SHARDS = 128
OUTPUT = os.path.join(paths.RESULTS, "02_paired_records", "records")
SUITE = os.path.join(paths.CODE, "workloads", "paired_suite.py")
CHAIN = os.path.join(paths.HAMILTONIANS, "molecular_chain_4q.json")


def ml_cases():
    for classes in ("0,1,2", "3,5,8", "0,1,2,3", "2,4,6,8"):
        for samples in (128, 192, 256, 320):
            for features in (4, 6, 8, 10):
                for depth in (1, 2):
                    yield "ml_digits_c{}_{}s_{}q_d{}".format(classes.replace(",", "v"), samples, features, depth), {
                        "workloads": "ml",
                        "ml-dataset": "digits",
                        "digits-path": paths.DIGITS,
                        "digits-classes": classes,
                        "ml-samples": samples,
                        "ml-features": features,
                        "ml-classes": classes.count(",") + 1,
                        "ml-depth": depth,
                        "ml-steps": 300,
                        "mlp-steps": 300,
                        "mlp-hidden": 24,
                    }


def chemistry_cases():
    for layers in (1, 2):
        for grid in (17, 21, 25, 33):
            yield "chem_h2_l{}_grid{}".format(layers, grid), {
                "workloads": "chemistry",
                "chem-grid": grid,
                "chem-layers": layers,
            }
        for grid in (9, 13, 17):
            yield "chem_4q_l{}_grid{}".format(layers, grid), {
                "workloads": "chemistry",
                "chem-grid": grid,
                "chem-layers": layers,
                "chem-hamiltonian-json": CHAIN,
            }


def optimization_cases():
    for nodes in (4, 5, 6, 7):
        for graph in ("ring", "chordal", "ladder"):
            for grid in (7, 9, 11, 13):
                yield "qaoa_{}_{}n_grid{}".format(graph, nodes, grid), {
                    "workloads": "optimization",
                    "opt-nodes": nodes,
                    "opt-graph": graph,
                    "opt-grid": grid,
                }


def simulation_cases():
    for model in ("tfim", "heisenberg"):
        for qubits in (4, 5, 6, 7):
            for steps in (4, 6, 8, 10):
                yield "sim_{}_{}q_{}steps".format(model, qubits, steps), {
                    "workloads": "simulation",
                    "sim-model": model,
                    "sim-qubits": qubits,
                    "sim-steps": steps,
                    "sim-time": 0.8,
                }


def enumerate_cases():
    index = 0
    for family in (ml_cases, chemistry_cases, optimization_cases, simulation_cases):
        for repeat in range(REPEATS):
            for base_seed in SEEDS:
                seed = base_seed + 1000 * repeat
                for name, options in family():
                    record_id = "c{}_{}_r{}_seed{}".format(index % SHARDS, name, repeat, seed)
                    yield record_id, {**options, "seed": seed}
                    index += 1


def command(record_id, options):
    arguments = [text for name, value in options.items() for text in ("--" + name, str(value))]
    output = os.path.join(OUTPUT, record_id + ".json")
    return [sys.executable, SUITE, *arguments, "--entangle", "--output", output]


def worker_environment():
    environment = dict(os.environ)
    if "SLURM_LOCALID" in environment:
        environment["CUDA_VISIBLE_DEVICES"] = environment["SLURM_LOCALID"]
    return environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["list", "run"])
    parser.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    parser.add_argument("--ranks", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    cases = list(enumerate_cases())
    if args.mode == "list":
        for record_id, _ in cases:
            print(record_id)
        print("{} records".format(len(cases)))
        return
    os.makedirs(OUTPUT, exist_ok=True)
    failed = 0
    for record_id, options in cases[args.rank::args.ranks]:
        if os.path.exists(os.path.join(OUTPUT, record_id + ".json")):
            continue
        try:
            subprocess.run(
                command(record_id, options),
                check=True,
                timeout=args.timeout,
                stdout=subprocess.DEVNULL,
                env=worker_environment(),
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            failed += 1
            print("{}: {}".format(record_id, type(error).__name__), flush=True)
    print("rank {} of {}: {} records failed".format(args.rank, args.ranks, failed))


if __name__ == "__main__":
    main()
