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
| `dist` | Float or null | 0 to 5,000 (provisional; training maximum is about 3,710) |

The API derives `weight_missing` from whether `total_weight_g` is null. The caller does not send it, so the two can never contradict each other. The model receives the same eight features as in Project 1.

Values inside the allowed range but outside the training range are accepted, so the service does not fail on legitimate new orders. The monitor reports the share of such orders.

**Response:** `late_probability`, `flagged`, `cutoff_used`, `cutoff_source` (reference or rolling) and `model_version`.

**Errors:** invalid input returns HTTP 422 with a message for each failing field.

`GET /health` reports service status, whether the model is loaded, the model version, and which cutoff source is currently in use.

**Model artifact.** The final pipeline is saved with joblib, together with the reference data the monitor needs (training score distribution, feature reference bins, reference cutoff). The model is loaded once at startup. The model version is stored in the artifact and appears in every response and log line.

## 2. Alert rule

A fixed probability threshold failed to transfer from validation to the test period in Project 1, so the service uses a moving, budget-based rule.

1. Rolling window: 100 previous prediction scores.
2. Flagging budget: 20%.
3. Rolling cutoff: 80th percentile of the previous 100 scores.
4. The current prediction is evaluated before its score is added to the window.

**Startup.** During startup, the service uses the reference cutoff until 100 previous prediction scores have been collected. The reference cutoff is the median of the five fold-specific 80th-percentile thresholds calculated from the out-of-fold training predictions.

reference cutoff is:
\[
\boxed{0.056472623840163834}
\]

**State.** The rolling score window is maintained in application memory. Restarting the service resets the window, so the reference cutoff is used again until 100 new prediction scores have been collected. The service assumes a single worker process because multiple workers would maintain separate rolling windows.

**Choosing X.** The default budget is 20%, chosen from the within-fold evaluation (budget_evaluation.md): lift 1.77, recall 35%, and every slice up to 20% has a lift above 1.4. The budget is a configuration setting, and the final value depends on the cost ratio between a premium upgrade and a late delivery.

**Consequences of a moving cutoff:**
- The flagged share is constant by design, so it is not a drift signal. The monitor tracks the **cutoff value** (against the reference cutoff) and the score distribution instead.
- The same probability can be flagged in one week and not in another, which is why the response includes the cutoff.
- The service demonstrates the pattern but does not repair the model's weakness: in Project 1, flagging the top 31% of test orders gave 4.2% precision against a 3.6% base rate.

## 3. Request log

Each prediction request is recorded in a JSON Lines (JSONL) log. Each record captures the prediction timestamp, model version, optional `order_id`, validated input features, derived `weight_missing` value, predicted late-delivery probability, cutoff used, cutoff source and final flag. The log provides the historical prediction records used for monitoring and backtesting. When actual delivery outcomes become available, they can be joined to predictions using `order_id`.

## 4. Drift monitoring

## 4. Drift monitoring

**Reference:** The training data's `promised_days` distribution, grouped into the four categories used in Project 1: 3–10, 11–20, 21–30 and above 30 days.

**Monitoring window:** The API maintains a rolling feature window containing the 500 most recent incoming orders. The monitor compares the promised-days distribution in this window against the training reference distribution.

**Drift measure:** Population Stability Index (PSI) is used to quantify the difference between the reference and current promised-days distributions.

\[
PSI = \sum_i (A_i-E_i)\ln\left(\frac{A_i}{E_i}\right)
\]

Where \(A_i\) is the current share and \(E_i\) is the expected reference share for category \(i\). A small epsilon of 0.0001 is used to avoid division or logarithm problems when a category has a zero share.

**Interpretation thresholds:**

| PSI value | Status |
| :--- | :--- |
| Below 0.10 | Stable |
| 0.10 to below 0.25 | Warning |
| 0.25 or above | Significant drift |

The historical backtest calculates monthly PSI by comparing each month's promised-days distribution with the training reference distribution. The API's rolling-window monitor and the monthly backtest therefore use different observation windows, but the same reference categories and PSI interpretation thresholds.

The monitoring report also provides context through the promised-days mix, average predicted probability and flagged share.

PSI measures changes in the input feature distribution. It does not, by itself, establish that prediction quality has deteriorated. Actual delivery outcomes must also be examined to understand whether the model's predictions remain reliable.

## 5. Alarm rules and backtesting
**Alarm thresholds:** The backtest uses the following PSI interpretation rules, defined before evaluating the monthly results:

| PSI value | Classification |
| :--- | :--- |
| Below 0.10 | Stable |
| 0.10 to below 0.25 | Warning |
| 0.25 or above | Significant drift |

**Backtesting protocol:**

- The historical backtest processes delivered orders chronologically from September 2016 to August 2018.
- Monthly PSI results are reported from January 2017 to August 2018. The initial months are excluded from the main report because they contain too few observations for meaningful monthly monitoring.
- Each month's promised-days distribution is compared with the training reference distribution.
- The analysis also examines the actual late-delivery rate and mean predicted probability to investigate whether detected feature drift coincides with changes in delivery outcomes and model predictions.
- The main periods of interest are November 2017 to March 2018, when late-delivery rates increased, and June to August 2018, the locked test period.

**Backtesting findings:**

The monitor identified significant promised-days drift in several months, including December 2017, May 2018, July 2018 and August 2018. It also produced warning-level results in several other months.

August 2018 recorded a PSI of **2.846927**, indicating a substantial change in the promised-days distribution compared with the training reference.

The August investigation also compared predicted probabilities with actual late-delivery rates. This provided additional evidence for assessing model reliability, since feature drift alone does not establish a decline in predictive performance.

The complete month-by-month PSI results and the August investigation are documented in the project README.

## 6. Tests

The project includes automated tests covering input validation, API behaviour, rolling alert logic and PSI calculations.

- **Schema validation:** Checks valid inputs, field constraints, rejection of invalid values, and the relationship between `n_sellers` and `n_items`.
- **API:** Checks the health endpoint and prediction response, including the returned probability, flag, cutoff information and model version.
- **Rolling alert rule:** Checks the reference cutoff during startup and the rolling cutoff after the required score window has been populated.
- **Drift monitoring:** Checks that identical distributions produce a PSI near zero and that a deliberately shifted distribution produces a higher PSI and the appropriate drift classification.

All five automated tests pass.

## 7. Design limitations

- **Feature drift is not performance drift.** A change in input distributions does not automatically mean prediction quality has deteriorated. Likewise, the absence of detected drift does not guarantee that the model remains reliable.
- **The rolling cutoff controls flag volume, not prediction quality.** Maintaining a 20% flagging budget does not guarantee that flagged orders are more likely to be late.
- **Feature consistency depends on the caller.** The API accepts precomputed purchase-time features. A different distance or weight calculation could introduce training-serving skew. The feature definitions and calculations must therefore remain consistent with Project 1.
- **Delayed outcomes limit immediate evaluation.** Actual delivery outcomes become available only after delivery. The request log retains prediction information and `order_id` to support later outcome analysis.
- **Rolling state is held in memory.** Restarting the service resets the 100-score rolling window, requiring the reference cutoff to be used until the window is populated again. The service assumes a single worker process.
- **Monitoring has a limited scope.** The implemented drift monitor focuses on the promised-days distribution using PSI. It does not monitor every model feature or automatically detect all forms of model degradation.
- **Reference and window choices affect results.** Monitoring results depend on the reference distribution, the 500-order feature window and the selected PSI thresholds.
- **No automatic retraining or model correction is performed.** The monitor provides early warnings for investigation; it does not repair the model or prove that predictions are accurate or inaccurate.

## 8. Final design decisions

The following decisions were made during implementation:

| Decision | Final choice |
| :--- | :--- |
| Flagging budget | 20% |
| Rolling score window | 100 previous prediction scores |
| Rolling cutoff | 80th percentile |
| Startup cutoff | Reference cutoff of 0.056472623840163834 |
| Reference cutoff calculation | Median of five fold-specific 80th-percentile thresholds |
| Feature monitoring window | 500 most recent orders |
| Drift metric | PSI on the promised-days distribution |
| Promised-days categories | 3–10, 11–20, 21–30 and above 30 days |
| PSI thresholds | 0.10 for warning and 0.25 for significant drift |
| Request logging | JSON Lines (JSONL) |
| Rolling window state | In-memory; reset on service restart |

**Remaining limitations and possible extensions:**

- Persisting the rolling score window across service restarts.
- Monitoring additional model features and prediction-score distributions.
- Joining logged predictions with actual delivery outcomes for ongoing performance evaluation.
- Deploying the API and introducing authentication if the service is used beyond a local demonstration.

These extensions are outside the completed project's scope.