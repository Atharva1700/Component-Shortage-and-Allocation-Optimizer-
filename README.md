# Component Shortage and Allocation Optimizer

Allocates scarce component supply to build orders, and compares three methods over 1,000 simulated
shortage scenarios (30 build orders, 25 components, 12-week horizon each).

## Layout
- `shortage/sim.py`: scenario generator. Inventory, 1-3 scheduled deliveries per component, supplier-driven late probability (1-3 week delays), build orders with due weeks and component quantities.
- `shortage/risk.py`: scikit-learn `GradientBoostingClassifier` predicting late delivery from supplier features. The hidden true probabilities are never shown to it.
- `shortage/allocate.py`: first-come-first-served (`fcfs`), OR-Tools CP-SAT maximising on-time orders (`cpsat`), and earliest-due-first execution against realized supply (`realized_on_time`).
- `bench/run_sims.py`: runs 1,000 scenarios → `results/summary.json`, `results/scenarios.csv`, `results/missed_dates.png`.
- `tests/test_allocate.py`: hand-checked cases (FCFS ordering, CP-SAT choosing two small orders over one large, cumulative supply, earliest-due-first execution).

Run: `pip install -r requirements.txt`, `pytest tests/`, `python bench/run_sims.py`.

## Results (1,000 scenarios, 30,000 build orders)
| Method | Missed build dates | vs FCFS |
|---|---|---|
| FCFS | 9,360 | baseline |
| CP-SAT on planned supply | 8,983 | 4.0% fewer |
| CP-SAT + risk haircut | 9,002 | 3.8% fewer |

- The risk model's holdout AUC is 0.69 and its Brier score (0.2235) is close to the hidden true probabilities' (0.2208), against 0.2498 for always predicting the base rate.
- Adding the risk model did not reduce missed dates here: it improved 329 scenarios and worsened 108 versus FCFS, but the totals are essentially the same as plain CP-SAT.
- **The 20% target is not reproduced.** Under these assumptions the optimizer removes about 4% of missed build dates.

### Bug found during the run, and how it changed the result
My first risk haircut dropped each late delivery from supply entirely. That made the risk arm 5% worse than FCFS. A late delivery still arrives 1–3 weeks later, so the fix shifts the late share forward by two weeks (the mean delay) instead of removing it. The first run's output is kept in `results/summary_v1_haircut_dropped_late.json`.

## Not done or substituted
- **Tableau was not used.** The chart is a matplotlib bar chart, and results are CSV.
- **pandas was not used.** Results go through the standard `csv` module.
- The scenarios are synthetic, with made-up supplier features and a made-up late-delivery model. The gain depends on those assumptions and is not a claim about any real supply chain.
- Missed build dates are counted unweighted. The solver maximises the count of on-time orders and does not prioritise by business value.
- Execution assumes earliest-due-first and that partial kits are not built, which is a simplification.
