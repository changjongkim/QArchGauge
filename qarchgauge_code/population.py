import statistics

import quality
import records
from resource_model import build_case, record_demand, reliability


def evidence_at(shots):
    return [(row, quality.finite_shot_record(row, shots)) for row in records.declared_population()]


def eligible_at(shots, target=quality.TARGET_PASS_PROBABILITY):
    return [row for row, evidence in evidence_at(shots) if evidence["lower_bound"] >= target]


def deadline_table():
    measured = records.native_deadlines()
    rows = [row for row in records.declared_population() if row["record_id"] in measured]
    widths = {}
    for row in rows:
        widths.setdefault(row["sim_qubits"], []).append(measured[row["record_id"]])
    by_width = {width: statistics.median(values) for width, values in widths.items()}
    return {
        row["record_id"]: measured.get(row["record_id"], by_width.get(row["sim_qubits"]))
        for row in records.declared_population()
    }


def record_case(row, shots, deadline_sec, contract=None, **options):
    demand = record_demand(row, shots)
    return build_case(demand, contract or reliability(demand), deadline_sec, **options)
