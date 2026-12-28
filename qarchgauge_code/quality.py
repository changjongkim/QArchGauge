import hashlib
import math

import numpy as np
from scipy.stats import beta, binom

import records

REPETITIONS = 200
TARGET_PASS_PROBABILITY = 0.9
CONFIDENCE = 0.95


def clopper_pearson(successes, trials):
    alpha = 1.0 - CONFIDENCE
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1.0 - alpha, successes + 1, trials - successes))
    return lower, upper


def classify(lower, upper, target=TARGET_PASS_PROBABILITY):
    if lower >= target:
        return "eligible"
    if upper < target:
        return "failed"
    return "inconclusive"


def population_generator(key, shots):
    digest = hashlib.sha256("{}:{}:population-ci-v1".format(key, shots).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def mechanism_generator(qubits, steps, shots):
    return np.random.default_rng(27013 + 1000000 * qubits + 1000 * steps + shots)


def analytic_pass_probability(shots, native, circuit, tolerance):
    plus = min(1.0, max(0.0, (1.0 + circuit) / 2.0))
    low = max(0, math.ceil(shots * (1.0 + native - tolerance) / 2.0 - 1.0e-12))
    high = min(shots, math.floor(shots * (1.0 + native + tolerance) / 2.0 + 1.0e-12))
    return float(binom.cdf(high, shots, plus) - binom.cdf(low - 1, shots, plus)) if high >= low else 0.0


def finite_shot(generator, shots, native, circuit, tolerance):
    plus = min(1.0, max(0.0, (1.0 + circuit) / 2.0))
    sampled = 2.0 * generator.binomial(shots, plus, size=REPETITIONS) / shots - 1.0
    gaps = np.abs(sampled - native)
    successes = int(np.count_nonzero(gaps <= tolerance + 1.0e-15))
    lower, upper = clopper_pearson(successes, REPETITIONS)
    return {
        "shots": shots,
        "tolerance": tolerance,
        "gaps": gaps,
        "successes": successes,
        "lower_bound": lower,
        "upper_bound": upper,
        "analytic_pass_probability": analytic_pass_probability(shots, native, circuit, tolerance),
        "classification": classify(lower, upper),
    }


def finite_shot_record(row, shots):
    return finite_shot(
        population_generator(records.sampling_key(row["record_id"]), shots),
        shots,
        float(row["native_quality"]),
        float(row["circuit_quality"]),
        records.TOLERANCE[row["workload"]],
    )


def passes_at(evidence, multiplier):
    tolerance = evidence["tolerance"] * multiplier
    successes = sum(float(gap) <= tolerance for gap in evidence["gaps"])
    return clopper_pearson(successes, len(evidence["gaps"]))[0] >= TARGET_PASS_PROBABILITY
