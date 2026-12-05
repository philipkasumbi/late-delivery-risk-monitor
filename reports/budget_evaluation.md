## Flagging Budget Evaluation Using Five-Fold Time-Series Validation

To assess how the model performs under different operational flagging budgets, I evaluated the top 10%, 20% and 30% highest-risk orders independently within each of the five chronological validation folds. This matches how the service will work, because it flags the top share of a recent window and not a fixed probability. For each budget I calculated precision, recall and lift, where lift is precision divided by the actual late-delivery rate of the same validation fold. I then calculated the mean and the sample standard deviation (ddof=1) across the five folds.

### Results

| Flagging budget | Mean precision | Precision SD | Mean recall | Recall SD | Mean lift | Lift SD |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 16.26% | 8.78 pp | 21.31% | 5.73 pp | 2.13x | 0.57 |
| 20% | 13.87% | 8.33 pp | 35.39% | 7.64 pp | 1.77x | 0.38 |
| 30% | 12.57% | 7.86 pp | 47.22% | 7.04 pp | 1.57x | 0.23 |

*pp denotes percentage points.*

The large precision standard deviations mostly reflect the different late rates of the folds (3.4% to 17.4%), not uncertainty about the budget. Lift removes that effect, so it is the better basis for comparing budgets.

### What each extra slice of flags adds

Recall equals lift multiplied by the budget, so the lift of each additional slice of flagged orders is the extra recall divided by the extra budget:

| Slice of orders (ranked by risk) | Extra recall | Lift of the slice | Approximate precision of the slice |
|---|---:|---:|---:|
| Top 10% | 21.3 pp | 2.13x | 16.3% |
| 10% to 20% | 14.1 pp | 1.41x | about 12% |
| 20% to 30% | 11.8 pp | 1.18x | about 10% |

The approximate precision uses the pooled validation late rate of 8.3%. The slices add recall, but each one is less precise than the last, and the 20% to 30% slice is only about 1.2 times better than random selection.

### Interpretation

Mean precision and lift fall steadily as the budget grows, while recall rises. The 10% budget has the highest mean precision (16.26%) and lift (2.13x), so the model concentrates late deliveries best among its highest-risk predictions. Raising the budget to 20% lifts mean recall to 35.39% and lowers precision to 13.87%. At 30%, mean recall is 47.22% and precision is 12.57%. Mean precision fell by 3.68 percentage points between the 10% and 30% budgets, a relative drop of about 23%.

All three budgets have a mean lift above 1, so each identifies late deliveries better than random selection. The slices show the diminishing returns: most of the benefit sits in the top 10% to 20% of orders, and the 20% to 30% slice is close to random.

The standard deviations show that results vary a lot across periods, so the mean results should not be read as guaranteed performance in any future period. The precision difference between budgets is best judged fold by fold, not from the standard deviations of each budget.

### Choosing a budget

A budget pays off only while the precision of its flags times the value of avoiding one late delivery exceeds the cost of one premium upgrade. In other words, the value of an avoided late delivery must be larger than the upgrade cost divided by the precision. At the top 10% (precision about 16%) that means roughly 6 times the upgrade cost. For the 20% to 30% slice (precision about 10%) it means roughly 10 times.

The data cannot settle this, because the costs are unknown. As a working default, 20% keeps every slice above a lift of 1.4 and reaches 35% recall. A 10% budget is the choice if premium upgrades are expensive, and 30% is justified only if a missed late delivery costs more than about ten upgrades. Even 30% reaches 47% recall, below the 50% recall floor proposed in Project 1, so that floor cannot be met by a budget under 30% and the extra flags it would need are close to random.

The final budget should depend on the cost of premium shipping on orders that would have arrived on time, set against the cost of late deliveries that are missed. These findings give a basis for the alerting policy in the scoring service. They do not establish that any one budget is operationally optimal.
