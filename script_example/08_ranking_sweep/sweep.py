import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import quality
import records
from inversion import rank, rounded
from resource_model import build_case, record_demand, reliability, runtime
from scenarios import T_POLICIES, balanced_design

PROBES = (2.0, 10.0, 100.0)
POPULATION = {row["record_id"]: row for row in records.declared_population()}


@lru_cache(maxsize=None)
def evidence(record_id, shots):
    return quality.finite_shot_record(POPULATION[record_id], shots)


@lru_cache(maxsize=None)
def passes_quality(record_id, shots, multiplier):
    return quality.passes_at(evidence(record_id, shots), multiplier)


def ready_width(demand, mode):
    if mode == "serial_evaluation_ready":
        return demand.shots / demand.evaluations
    return demand.shots


def build(row, scenario):
    demand = record_demand(row, scenario["shots"])
    contract = reliability(
        demand,
        scenario["application_failure_budget"],
        scenario["physical_error_rate"],
        T_POLICIES[scenario["t_mode"]],
    )
    case = build_case(
        demand,
        contract,
        float(row["native_runtime_sec"]) * scenario["native_deadline_factor"],
        lanes=float(scenario["useful_lanes"]),
        replicated=scenario["lane_realization_mode"] == "physical_replication",
        overlap=scenario["overlap_rho"],
        supply=scenario["factory_supply_multiplier"],
        round_sec=scenario["syndrome_round_sec"],
        decoder_sec=scenario["decoder_service_sec"],
        ready_width=ready_width(demand, scenario["dependency_mode"]),
    )
    return case, contract


def rank_case(case):
    ranking = rank(case)
    first, one_factor, joint = ranking["first"], ranking["one_factor_successor"], ranking["successor"]
    result = {
        "first_target": first,
        "one_factor_successor": one_factor,
        "joint_successor": joint,
        "runtime_sec": runtime(case),
        "isolated_gain_of_joint_successor": ranking["gain"][joint],
        "one_factor_to_joint_runtime": runtime(case, {first: 10.0, one_factor: 10.0})
        / runtime(case, {first: 10.0, joint: 10.0}),
        "one_factor_meets_deadline": int(runtime(case, {first: math.inf, one_factor: 10.0}) < case.deadline_sec),
        "joint_meets_deadline": int(runtime(case, {first: math.inf, joint: 10.0}) < case.deadline_sec),
    }
    for probe in PROBES:
        tie_free = rank(case, probe, form=rounded)
        result["tie_free_first_{:.0f}x".format(probe)] = tie_free["first"]
    return result


def evaluate(scenario):
    rows = []
    for record_id, row in POPULATION.items():
        result = {"record_id": record_id, "workload": "simulation", **scenario}
        if not passes_quality(record_id, scenario["shots"], scenario["tolerance_multiplier"]):
            result["outcome"] = "quality gate"
        else:
            case, contract = build(row, scenario)
            if not contract.synthesis_feasible:
                result["outcome"] = "rotation synthesis"
            elif contract.protocol is None:
                result["outcome"] = "factory protocol"
            elif runtime(case) < case.deadline_sec:
                result["outcome"] = "advantage"
            else:
                result["outcome"] = "ranked"
                result.update(rank_case(case))
        rows.append(result)
    return rows


def evaluate_other_workloads(scenarios):
    traces = {}
    for row in records.read_rows("finite_shot_other_workloads.csv"):
        traces[row["record_id"], int(row["shots"])] = row
    rows = []
    for scenario in scenarios:
        for (record_id, shots), trace in traces.items():
            if shots != scenario["shots"]:
                continue
            gaps = [float(value) for value in trace["quality_gaps"].split()]
            tolerance = float(trace["quality_tolerance"]) * scenario["tolerance_multiplier"]
            measured = sum(gap <= tolerance for gap in gaps) >= 0.9 * len(gaps)
            complete = trace["same_record_trace"] == "1" and trace["full_algorithm_loop"] == "1"
            outcome = "eligible" if measured and complete else "quality gate"
            rows.append({"record_id": record_id, "workload": trace["workload"], **scenario, "outcome": outcome})
    return rows


def main():
    scenarios = balanced_design()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(evaluate, scenarios, chunksize=8) for row in group]
    rows += evaluate_other_workloads(scenarios)
    rows.sort(key=lambda row: (row["scenario_id"], row["workload"], row["record_id"]))
    first = next(row for row in rows if row["outcome"] == "ranked")
    rows[0] = {**dict.fromkeys(first, ""), **rows[0]}
    print(records.write_rows("08_ranking_sweep/cases.csv", rows), len(rows))


if __name__ == "__main__":
    main()
