import json
import random

DESIGN_POINTS = 384
DESIGN_SEED = 27013
PARAMETERS = {
    "dependency_mode": ["aggregate_ready", "group_wave_ready", "serial_evaluation_ready"],
    "tolerance_multiplier": [0.5, 1.0, 2.0],
    "shots": [1000, 10000, 100000],
    "useful_lanes": [1000, 10000, 100000],
    "lane_realization_mode": ["temporal_reuse", "physical_replication"],
    "t_mode": ["fixed_16", "fixed_32", "reliability_leading"],
    "application_failure_budget": [0.01, 0.001],
    "physical_error_rate": [1.0e-3, 1.0e-4],
    "factory_supply_multiplier": [1.0, 100.0, 10000.0, 50000.0],
    "syndrome_round_sec": [0.4e-6, 0.1e-6],
    "decoder_service_sec": [1.0e-6, 5.0e-6, 63.0e-6],
    "native_deadline_factor": [0.5, 1.0, 2.0],
    "overlap_rho": [0.0, 0.5, 1.0],
}
T_POLICIES = {"fixed_16": 16, "fixed_32": 32, "reliability_leading": "required"}


def balanced_design(count=DESIGN_POINTS, seed=DESIGN_SEED):
    generator = random.Random(seed)
    columns = {}
    for name, levels in PARAMETERS.items():
        column = [levels[index % len(levels)] for index in range(count)]
        generator.shuffle(column)
        columns[name] = column
    scenarios, seen = [], set()
    for index in range(count):
        values = {name: columns[name][index] for name in PARAMETERS}
        signature = json.dumps(values, sort_keys=True)
        if signature not in seen:
            seen.add(signature)
            scenarios.append({"scenario_id": "dse-{:04d}".format(index), **values})
    return scenarios
