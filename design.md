# Design: Late Delivery Risk Scoring & Drift Monitoring

## 0. Scope

**Goal.** Score the late-delivery risk of each new order, and detect when the model should no longer be trusted. The Project 1 model is reused as it is.

**In scope:** a scoring API, a rolling alert rule, a request log, a drift monitor, a month-by-month backtest, tests and a README.

**Out of scope:** authentication, hosting and deployment, automatic retraining, improving the model itself, dashboards.

**Done means:**
- The API runs locally and passes its tests.
- The drift monitor produces a report from the request log.
- The backtest shows whether the monitor alarmed in the periods that went wrong in Project 1, including any false alarms and missed detections.
- The README explains how to run everything and shows an example request.

## 1. Scoring API

The caller sends the purchase-time features already computed, not raw data such as zip codes or item lists. This keeps the service small. The risk (training-serving skew) is covered in section 7.

`POST /predict` accepts one order at a time.

| Field | Type | Validation |
|---|---|---|
| `order_id` | String, optional | Used only to join real outcomes later |
| `promised_days` | Integer | 0 to 200 (provisional; training maximum is 156) |
| `n_items` | Integer | At least 1 |
| `n_sellers` | Integer | At least 1, and cannot exceed `n_items` |
| `total_freight` | Float | Non-negative |
| `total_price` | Float | Greater than 0 |
| `total_weight_g` | Float or null | Non-negative when provided |
| `dist_km_max` | Float or null | 0 to 5,000 (provisional; training maximum is about 3,710) |

The API derives `weight_missing` from whether `total_weight_g` is null. The caller does not send it, so the two can never contradict each other. The model receives the same eight features as in Project 1.

Values inside the allowed range but outside the training range are accepted, so the service does not fail on legitimate new orders. The monitor reports the share of such orders.

**Response:** `late_probability`, `flagged`, `cutoff_used`, `cutoff_source` (reference or rolling) and `model_version`.

**Errors:** invalid input returns HTTP 422 with a message for each failing field.

`GET /health` reports service status, whether the model is loaded, the model version, and which cutoff source is currently in use.

**Model artifact.** The final pipeline is saved with joblib, together with the reference data the monitor needs (training score distribution, feature reference bins, reference cutoff). The model is loaded once at startup. The model version is stored in the artifact and appears in every response and log line.

## 2. Alert rule

A fixed probability threshold failed to transfer from validation to the test period in Project 1, so the service uses a moving, budget-based rule.

1. A rolling window holds the scores of the most recent N orders.
2. The cutoff is the score that leaves a share X of the window above it (the flagging budget).
3. A new order is flagged if its score exceeds the cutoff. The cutoff is computed **before** the new score is added.
4. The new score is then added to the window and the oldest score is removed.

**Startup.** Until the window holds a minimum number of scores, the service uses a reference cutoff: the same quantile (1 − X) of the Project 1 out-of-fold scores.

**State.** The window is saved to disk (a small file or a SQLite table), so a restart does not reset it. The service assumes a single worker process, because two workers would each keep a different window.

**Choosing X.** The default budget is 20%, chosen from the within-fold evaluation (budget_evaluation.md): lift 1.77, recall 35%, and every slice up to 20% has a lift above 1.4. The budget is a configuration setting, and the final value depends on the cost ratio between a premium upgrade and a late delivery.

**Consequences of a moving cutoff:**
- The flagged share is constant by design, so it is not a drift signal. The monitor tracks the **cutoff value** (against the reference cutoff) and the score distribution instead.
- The same probability can be flagged in one week and not in another, which is why the response includes the cutoff.
- The service demonstrates the pattern but does not repair the model's weakness: in Project 1, flagging the top 31% of test orders gave 4.2% precision against a 3.6% base rate.

## 3. Request log

Every request is appended to a log file (JSON lines or SQLite) with: timestamp, model version, order_id if given, validated inputs, `weight_missing`, `late_probability`, cutoff used, cutoff source and the flag. The drift monitor reads from this log. When real delivery outcomes become available, they can be joined by `order_id`.

## 4. Drift monitoring

**Reference:** the training data (up to May 2018) and its scores. **Window:** the most recent orders from the log (a calendar month in the backtest), with a minimum window size before a report is produced.

| What | Measure |
|---|---|
| `promised_days` | PSI on the Project 1 bins: 3 to 10, 11 to 20, 21 to 30, above 30 |
| `total_freight`, `total_price`, `total_weight_g`, `dist_km_max` | PSI on bins taken from the training deciles |
| `n_items`, `n_sellers` | Change in the share of orders with more than one item or seller (PSI is unstable on near-constant features) |
| Missing values | Change in the share with missing distance and missing weight |
| Out-of-range values | Share of orders outside the training range, per feature |
| Scores | PSI on the score distribution (bins from training score deciles) |
| Cutoff | Moving cutoff divided by the reference cutoff |

## 5. Alarm rules and backtesting

**Limits are fixed before the backtest is run.** PSI uses the common rule of thumb: below 0.10 stable, 0.10 to 0.25 warning, above 0.25 alarm. Limits for the share-based measures and the cutoff ratio are set from the quiet early months or from a stated rule, and are not adjusted afterwards to make the backtest look good.

**Protocol.**
- The monitor runs month by month from January 2017 to August 2018, skipping months below the minimum window size.
- The problem periods are defined in advance: November 2017 to March 2018 (late-rate spikes) and June to August 2018 (the test period where the threshold failed).
- Months before June 2018 are in the model's training data, so score-based measures there are in-sample and slightly optimistic. Input-feature measures are unaffected. Both are reported.
- The report lists, for each month, which measures alarmed, then counts alarms inside the problem periods, false alarms outside them, and missed detections.

## 6. Tests

- **API:** a valid request returns 200 with all response fields; an invalid request returns 422; a null weight sets `weight_missing` to true.
- **Drift:** an identical sample gives a PSI near 0 and no alarm; a deliberately shifted sample raises an alarm.
- **Alert rule:** known scores give the expected cutoff, and a fresh service uses the reference cutoff.

## 7. Design limitations

- Input drift does not automatically mean prediction quality has dropped, and no detected drift does not guarantee it has not.
- A moving cutoff controls the flag volume but does not make the flagged orders more likely to be late.
- The caller computes the features. A different distance or weight calculation would silently break the model. The mitigation is to document each field, and to reuse the feature functions from `src/` in any helper.
- Real outcomes arrive days later, so prediction quality cannot be checked at once. A later extension can compare predicted probabilities with actual late rates once outcomes are joined.
- The window state assumes one worker process.
- Monitoring results depend on the choice of reference data, window size and limits.
- The monitor is an early-warning system, not proof that the model is accurate or inaccurate.

## 8. Open decisions
- Flagging budget: default 20%, to be confirmed with the business once the cost of a premium upgrade against a late delivery is known
- Window size N and the minimum before switching to the rolling cutoff. A starting point is about one week of 2018 order volume.
- Minimum window size for the drift monitor.
- Limits for the share-based measures and the cutoff ratio.
- Confirm the provisional upper limits for `promised_days` and `dist` against the training data.
