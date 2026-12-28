import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import binom

THRESHOLD_PREFACTOR = 0.03
THRESHOLD = 0.01
FACTORIES = 64
FACTORY_CYCLES_PER_T_STATE = 15
COMMUNICATION_SEC = 7.8e-6
HOST_SEC_PER_EVALUATION = 5.0e-6
FACTORY_PROTOCOLS = (
    {"output_error": 4.4e-8, "physical_qubits": 810, "syndrome_rounds": 18.1},
    {"output_error": 1.5e-9, "physical_qubits": 762, "syndrome_rounds": 36.2},
    {"output_error": 9.3e-10, "physical_qubits": 1150, "syndrome_rounds": 18.1},
    {"output_error": 1.9e-11, "physical_qubits": 2070, "syndrome_rounds": 30.0},
    {"output_error": 2.4e-15, "physical_qubits": 16400, "syndrome_rounds": 90.3},
    {"output_error": 6.3e-25, "physical_qubits": 18600, "syndrome_rounds": 67.8},
)
RESOURCES = ("supply", "logical", "shot", "decoder", "host")
RESOURCE_NAMES = {
    "supply": "coupled T-state supply stack",
    "logical": "logical-cycle latency",
    "shot": "shot parallelism",
    "decoder": "decoder reaction",
    "host": "host feedback",
}


@dataclass(frozen=True)
class Demand:
    qubits: int
    shots: float
    evaluations: float
    locations: float
    gate_cycles: float
    rotations: float


@dataclass(frozen=True)
class Reliability:
    distance: int
    t_per_rotation: int
    required_t_per_rotation: int
    synthesis_feasible: bool
    protocol: dict


@dataclass(frozen=True)
class Case:
    demand: Demand
    distance: int
    t_per_rotation: int
    factory_qubits: float
    deadline_sec: float
    lanes: float = 10000.0
    replicated: bool = True
    overlap: float = 1.0
    supply: float = 1.0
    round_sec: float = 0.4e-6
    decoder_sec: float = 5.0e-6
    t_state_sec: float = None
    movement_sec: float = 0.0
    ready_width: float = None

    @property
    def ready(self):
        return self.ready_width or self.demand.shots

    @property
    def t_states(self):
        return max(1.0, self.demand.rotations) * self.t_per_rotation

    @property
    def cycle_sec(self):
        return self.distance * self.round_sec

    @property
    def data_blocks(self):
        return min(self.lanes, self.ready) if self.replicated else 1


def circuit_demand(qubits, one_qubit, two_qubit, rotations, measurements, shots, evaluations=1):
    executions = float(shots) * evaluations
    return Demand(
        qubits=qubits,
        shots=executions,
        evaluations=float(evaluations),
        locations=executions * (one_qubit + 2.0 * two_qubit + measurements),
        gate_cycles=executions * (one_qubit + 4.0 * two_qubit + measurements),
        rotations=executions * rotations,
    )


def record_demand(row, shots):
    one_qubit = float(row["one_qubit_gates"])
    return circuit_demand(
        int(row["sim_qubits"]),
        one_qubit,
        float(row["two_qubit_gates"]),
        one_qubit,
        float(row["measurement_ops"]),
        shots,
    )


def logical_error_rate(distance, physical_error):
    return THRESHOLD_PREFACTOR * (physical_error / THRESHOLD) ** ((distance + 1) // 2)


def select_distance(locations, budget, physical_error):
    for distance in range(3, 100, 2):
        if max(1.0, locations) * logical_error_rate(distance, physical_error) <= budget:
            return distance
    return 99


def required_t_count(rotation_error):
    return max(0, math.ceil(3.0 * math.log2(1.0 / min(1.0, max(1.0e-30, rotation_error)))))


def select_protocol(output_error):
    valid = [item for item in FACTORY_PROTOCOLS if item["output_error"] <= output_error]
    return min(valid, key=lambda item: (item["physical_qubits"], item["syndrome_rounds"])) if valid else None


def tolerated_shot_error(evidence, failure_budget):
    headroom = max(0.0, evidence["tolerance"] - float(np.quantile(evidence["gaps"], 0.9)))
    shots = evidence["shots"]
    bad_shots = math.floor(shots * headroom / 2.0)
    low, high = 0.0, 1.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if binom.sf(bad_shots, shots, middle) <= failure_budget:
            low = middle
        else:
            high = middle
    return low


def reliability(demand, failure_budget=0.01, physical_error=1.0e-3, t_policy="required", evidence=None):
    if evidence is None:
        budget = failure_budget / 3.0
        locations = demand.locations
        rotations = max(1.0, demand.rotations)
    else:
        budget = tolerated_shot_error(evidence, failure_budget) / 3.0
        locations = demand.locations / demand.shots
        rotations = max(1.0, demand.rotations / demand.shots)
    required = required_t_count(budget / rotations)
    t_count = required if t_policy == "required" else int(t_policy)
    t_states = rotations * t_count
    return Reliability(
        distance=select_distance(locations + t_states, budget, physical_error),
        t_per_rotation=t_count,
        required_t_per_rotation=required,
        synthesis_feasible=2.0 ** (-t_count / 3.0) <= budget / rotations,
        protocol=select_protocol(budget / max(1.0, t_states)),
    )


def build_case(demand, contract, deadline_sec, **options):
    return Case(
        demand=demand,
        distance=options.pop("distance", contract.distance),
        t_per_rotation=options.pop("t_per_rotation", contract.t_per_rotation),
        factory_qubits=options.pop("factory_qubits", (contract.protocol or {}).get("physical_qubits")),
        deadline_sec=deadline_sec,
        **options,
    )


def scaled(value, factor):
    return 0.0 if factor == math.inf else value * (1.0 / factor)


def runtime_terms(case, improve=None):
    improve = improve or {}
    demand = case.demand
    shot_factor = improve.get("shot", 1.0)
    lanes = demand.shots if shot_factor == math.inf else case.lanes * shot_factor
    lanes = min(max(1.0, lanes), case.ready) if case.replicated else 1.0

    supply_factor = improve.get("supply", 1.0)
    if supply_factor == math.inf:
        factory = 0.0
    else:
        factories = FACTORIES * case.supply * supply_factor
        if case.t_state_sec:
            work = case.t_states * case.t_state_sec
        else:
            work = case.t_states * FACTORY_CYCLES_PER_T_STATE * case.cycle_sec
        factory = work / max(1.0, factories)

    cycles = demand.gate_cycles + case.t_states
    logical = cycles * scaled(case.cycle_sec, improve.get("logical", 1.0)) / lanes
    reaction = scaled(case.decoder_sec + COMMUNICATION_SEC, improve.get("decoder", 1.0))
    decoder = demand.shots / lanes * reaction
    host = scaled(demand.evaluations * HOST_SEC_PER_EVALUATION, improve.get("host", 1.0))
    return factory, logical, decoder, host


def runtime(case, improve=None):
    factory, logical, decoder, host = runtime_terms(case, improve)
    longest = max(factory, logical, decoder)
    overlapped = longest + case.overlap * (factory + logical + decoder - longest)
    return overlapped + host + scaled(case.movement_sec, (improve or {}).get("movement", 1.0))


def deadline_ratio(case, improve=None):
    return runtime(case, improve) / case.deadline_sec


def with_supply(case, supply):
    return replace(case, supply=supply)


def physical_space(case, factories):
    blocks = int(math.ceil(case.data_blocks))
    data_checks = case.demand.qubits * case.distance ** 2 * blocks
    data = 2 * data_checks
    stack = factories * case.factory_qubits
    return {
        "data_qubits": data,
        "data_syndrome_bits_per_sec": data_checks / case.round_sec,
        "stack_qubits": stack,
        "stack_to_data_qubits": stack / data,
        "stack_to_data_syndrome_low": 0.5 * stack / data_checks,
        "stack_to_data_syndrome_high": stack / data_checks,
        "stack_to_data_decoders": factories / blocks,
        "total_qubits": data + stack,
    }
