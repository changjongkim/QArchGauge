import math

from resource_model import FACTORIES, RESOURCES, runtime, runtime_terms, with_supply

SUPPLY_STEPS = 480
SUPPLY_DECADES = 8.0


def exact(value):
    return value


def rounded(value):
    return float("{:.12e}".format(value))


def gains(case, factor, removed=(), resources=RESOURCES, form=exact):
    base = {name: math.inf for name in removed}
    before = runtime(case, base)
    return {
        name: form(before / max(1.0e-30, runtime(case, {**base, name: factor})))
        for name in resources
        if name not in removed
    }


def rank(case, probe=10.0, resources=RESOURCES, form=exact):
    gain = gains(case, probe, resources=resources, form=form)
    ceiling = gains(case, math.inf, resources=resources, form=form)
    order = sorted(gain, key=lambda name: (-gain[name], -ceiling[name], resources.index(name)))
    first = order[0]
    after = gains(case, probe, removed=(first,), resources=resources, form=form)
    joint = max(after, key=lambda name: (after[name], -resources.index(name)))
    return {
        "first": first,
        "one_factor_successor": order[1],
        "successor": joint,
        "gain": gain,
        "ceiling": ceiling,
        "gain_after_first": after,
    }


def crossover(case, probe=10.0):
    start = rank(case, probe)["first"]
    if start != "supply":
        return None
    below = 1.0
    for step in range(1, SUPPLY_STEPS + 1):
        above = 10.0 ** (SUPPLY_DECADES * step / SUPPLY_STEPS)
        target = rank(with_supply(case, above), probe)["first"]
        if target != start:
            break
        below = above
    else:
        return None
    for _ in range(80):
        middle = math.sqrt(below * above)
        if rank(with_supply(case, middle), probe, form=rounded)["first"] == start:
            below = middle
        else:
            above = middle
    supply = math.sqrt(below * above)
    return {
        "supply": supply,
        "target": target,
        "factories": supply * FACTORIES,
        "factories_per_lane": supply * FACTORIES / case.data_blocks,
    }


def break_even(case):
    factory, logical, decoder, host = runtime_terms(case)
    factories = factory * FACTORIES * case.supply / (logical + decoder + host)
    return {"supply": factories / FACTORIES, "factories": max(1, math.ceil(factories))}
