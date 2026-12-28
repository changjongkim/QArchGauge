import csv
import os
import statistics

import paths

CAMPAIGN = "practical_strongnative_32node_large128c0c127_20260704060230"
TOLERANCE = {"ml": 0.02, "chemistry": 0.01, "optimization": 0.02, "simulation": 0.01}


def read_rows(name, directory=paths.DATA):
    with open(os.path.join(directory, name), newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(name, rows, directory=None):
    directory = directory or paths.RESULTS
    path = os.path.join(directory, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_corpus(workload=None):
    rows = read_rows("corpus.csv")
    return [row for row in rows if workload in (None, row["workload"])]


def sampling_key(record_id):
    return "{}_{}".format(CAMPAIGN, record_id)


def noiseless_pass(row):
    return max(0.0, float(row["quality_gap"])) <= TOLERANCE[row["workload"]]


def structure(row):
    return row["sim_model"], int(row["sim_qubits"]), int(row["sim_steps"])


def declared_population():
    groups = {}
    for row in load_corpus("simulation"):
        if noiseless_pass(row):
            seed = int(row["seed"])
            groups.setdefault((structure(row), seed % 1000), []).append((seed // 1000, row["record_id"], row))
    return sorted((min(group)[2] for group in groups.values()), key=lambda row: row["record_id"])


def native_deadlines():
    fastest = {}
    for row in read_rows("native_deadline.csv"):
        runtime = float(row["runtime_sec"])
        name = row["record_id"]
        fastest[name] = min(runtime, fastest.get(name, runtime))
    return fastest


def spread(values):
    values = list(values)
    return min(values), statistics.median(values), max(values)


def show(label, values, form="{:,.6g}"):
    low, middle, high = spread(values)
    print("{:<44}{} ({}-{})".format(label, form.format(middle), form.format(low), form.format(high)))
