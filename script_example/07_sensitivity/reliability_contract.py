import population
import records
from inversion import break_even, rank
from resource_model import RESOURCE_NAMES, deadline_ratio, record_demand, reliability

SHOTS = 10000


def main():
    deadlines = population.deadline_table()
    eligible = [(row, evidence) for row, evidence in population.evidence_at(SHOTS) if evidence["classification"] == "eligible"]
    rows = []
    for failure_budget in (0.01, 0.001):
        for physical_error in (1.0e-3, 1.0e-4):
            for contract_name in ("strict", "tolerant"):
                supplies, targets = [], set()
                for row, evidence in eligible:
                    contract = reliability(
                        record_demand(row, SHOTS),
                        failure_budget,
                        physical_error,
                        evidence=evidence if contract_name == "tolerant" else None,
                    )
                    case = population.record_case(row, SHOTS, deadlines[row["record_id"]], contract)
                    supplies.append(break_even(case)["supply"])
                    targets.add(RESOURCE_NAMES[rank(case)["first"]])
                    met = deadline_ratio(case, {"supply": float("inf")}) < 1
                    rows.append({
                        "record_id": row["record_id"],
                        "failure_budget": failure_budget,
                        "physical_error": physical_error,
                        "contract": contract_name,
                        "distance": case.distance,
                        "t_per_rotation": case.t_per_rotation,
                        "break_even_supply": supplies[-1],
                        "first_target": RESOURCE_NAMES[rank(case)["first"]],
                        "deadline_met_unbounded": met,
                    })
                print("{:<8}{:<9}{:<10}{:,.0f}-{:,.0f}  first target: {}".format(
                    failure_budget, physical_error, contract_name, min(supplies), max(supplies), ", ".join(targets)))
    records.write_rows("07_sensitivity/reliability_contract.csv", rows)


if __name__ == "__main__":
    main()
