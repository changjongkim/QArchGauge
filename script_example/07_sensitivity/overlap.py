from collections import Counter

import population
import records
from inversion import crossover, rank
from resource_model import RESOURCE_NAMES

SHOTS = 10000


def main():
    deadlines = population.deadline_table()
    eligible = population.eligible_at(SHOTS)
    rows = []
    for overlap in (0.0, 0.5, 1.0):
        for probe in (2.0, 10.0, 100.0):
            group = []
            for row in eligible:
                case = population.record_case(row, SHOTS, deadlines[row["record_id"]], overlap=overlap)
                ranking = rank(case, probe)
                change = crossover(case, probe)
                group.append({
                    "record_id": row["record_id"],
                    "overlap": overlap,
                    "probe": probe,
                    "first_target": RESOURCE_NAMES[ranking["first"]],
                    "one_factor_successor": RESOURCE_NAMES[ranking["one_factor_successor"]],
                    "successor": RESOURCE_NAMES[ranking["successor"]],
                    "crossover_supply": change["supply"] if change else "",
                })
            rows += group
            print("overlap {} probe {:>3.0f}x: first {}, one-factor {}, joint {}".format(
                overlap,
                probe,
                *(dict(Counter(item[key] for item in group)) for key in ("first_target", "one_factor_successor", "successor")),
            ))
    records.write_rows("07_sensitivity/overlap.csv", rows)


if __name__ == "__main__":
    main()
