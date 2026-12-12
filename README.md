# Late Delivery Risk Scoring and Drift Monitoring

## Project Overview

This project extends an earlier late-delivery prediction model built using the Olist Brazilian E-Commerce dataset into a practical machine-learning monitoring system.

The system provides an API for scoring incoming orders, identifies potentially late deliveries using a rolling risk threshold, records prediction activity, and monitors changes in incoming data using Population Stability Index (PSI).

The central objective is not only to generate predictions, but also to monitor whether the data received by a deployed model continues to resemble the data on which it was trained.

## The Problem

Machine-learning models operate under the assumption that future data will remain reasonably consistent with the data used during development.

In real-world environments, however, customer behaviour, operational processes, and business conditions can change. These changes may affect the distribution of incoming features and potentially reduce the reliability of model predictions.

This project addresses that challenge by combining:

- Real-time-style prediction through a FastAPI application.
- A rolling threshold to maintain a defined prediction-flagging budget.
- Request and feature-window logging.
- PSI-based feature drift monitoring.
- Historical backtesting to examine how the monitoring system behaves over time.

## System Architecture

The application follows a simple workflow:

1. An order's purchase-time features are submitted to the prediction API.
2. The trained model estimates the probability of late delivery.
3. The prediction is compared with a reference or rolling threshold.
4. The prediction and relevant feature information are recorded.
5. A rolling feature window is used to monitor changes in incoming data.
6. PSI compares the current feature distribution against the training reference distribution.
7. Monitoring results indicate whether the feature distribution is stable, showing warning-level drift, or experiencing significant drift.

## Machine Learning Model

The system uses a HistGradientBoostingClassifier trained in the preceding Olist late-delivery prediction project.

The model uses eight purchase-time features:

- `promised_days`
- `n_items`
- `n_sellers`
- `total_freight`
- `total_price`
- `total_weight_g`
- `dist`
- `weight_missing`

The model produces a probability estimate for each order.

Only information available at purchase time is used for scoring. Actual delivery outcomes are not used as prediction inputs.

The trained model and its reference monitoring data are stored as artifacts:

- `artifacts/late_delivery_model.joblib`
- `artifacts/reference_data.json`

## Prediction Threshold Strategy

Rather than flagging orders using a fixed probability threshold throughout the entire monitoring process, the system uses a reference threshold initially and transitions to a rolling threshold.

The operational flagging budget is set at 20%.

The reference threshold is:

`0.056472623840163834`

The threshold strategy works as follows:

- The reference threshold is used while fewer than 100 previous prediction probabilities are available.
- Once 100 previous probabilities have accumulated, the system calculates the 80th percentile of the rolling score window.
- Subsequent predictions are evaluated against this rolling threshold.
- The current prediction is added to the score window after its threshold has been determined.

This approach aims to maintain an approximately 20% flagging rate over the rolling scoring window. It does not guarantee that 20% of orders will be flagged in every individual month.

## Drift Monitoring

The system monitors changes in `promised_days` using Population Stability Index (PSI).

PSI compares the distribution of a feature in the current observation window with its reference distribution from training data.

The implementation uses four promised-days categories:

- 3–10 days
- 11–20 days
- 21–30 days
- Above 30 days

The monitoring window contains up to 500 recent orders.

### PSI Interpretation

The project uses the following thresholds:

| PSI value | Interpretation |
|---|---|
| Below 0.10 | Stable |
| 0.10 to below 0.25 | Warning |
| 0.25 and above | Significant drift |

A PSI alert indicates a change in the monitored feature distribution. It does not, by itself, prove that model performance has deteriorated.

## Historical Backtesting

The monitoring system was evaluated through a chronological replay of the historical Olist order data.

The replay processed 96,470 delivered orders in chronological order, applying the prediction threshold strategy and updating the rolling feature and score windows.

Monthly monitoring results were calculated to examine:

- Actual late-delivery rate.
- Mean predicted probability.
- Percentage of orders flagged.
- Precision and recall.
- Monthly PSI.

The main reporting period was January 2017 to August 2018. The earlier September–November 2016 observations served as initial warm-up observations.

### Monthly PSI Findings

The backtest revealed changes in the promised-days distribution throughout the historical period.

| Month | PSI | Monitoring status |
|---|---:|---|
| Jan 2017 | 2.5251 | Significant drift |
| Feb 2017 | 0.8166 | Significant drift |
| Mar 2017 | 0.0920 | Stable |
| Apr 2017 | 0.3717 | Significant drift |
| May 2017 | 0.2061 | Warning |
| Jun 2017 | 0.0917 | Stable |
| Jul 2017 | 0.0727 | Stable |
| Aug 2017 | 0.2266 | Warning |
| Sep 2017 | 0.1370 | Warning |
| Oct 2017 | 0.1681 | Warning |
| Nov 2017 | 0.1063 | Warning |
| Dec 2017 | 0.4067 | Significant drift |
| Jan 2018 | 0.1159 | Warning |
| Feb 2018 | 0.2413 | Warning |
| Mar 2018 | 0.1969 | Warning |
| Apr 2018 | 0.0395 | Stable |
| May 2018 | 1.3864 | Significant drift |
| Jun 2018 | 0.0844 | Stable |
| Jul 2018 | 1.6130 | Significant drift |
| Aug 2018 | 2.8469 | Significant drift |

The results show that the monitored feature distribution was not consistently stable throughout the historical period.

## August 2018 Drift Investigation

August 2018 was selected for a deeper investigation because it recorded a PSI value of **2.846927**, indicating substantial drift in promised delivery days.

The final 500-order feature window showed the following distribution:

| Promised-days category | August 2018 | Training reference |
|---|---:|---:|
| 3–10 days | 48.8% | 1.3407% |
| 11–20 days | 39.2% | 26.1125% |
| 21–30 days | 8.0% | 51.5571% |
| Above 30 days | 4.0% | 20.9896% |

The most notable change was the increase in orders with promised delivery windows of 3–10 days, from approximately 1.34% in the training reference distribution to 48.8% in the final August feature window.

This substantial shift helps explain the high PSI value.

### Investigating Actual Delivery Outcomes

To understand how the distribution change related to delivery outcomes, all 6,351 August orders were grouped by promised delivery days.

| Promised-days category | Orders | Actual late-delivery rate |
|---|---:|---:|
| 3–10 days | 1,979 | 14.098% |
| 11–20 days | 2,772 | 3.644% |
| 21–30 days | 1,140 | 1.104% |
| Above 30 days | 460 | 0.000% |

The results show a strong association between shorter promised delivery windows and higher observed late-delivery rates during August 2018.

Orders with promised delivery windows of 3–10 days had a substantially higher late-delivery rate than orders in the other categories.

### Comparing Predictions with Actual Outcomes

The mean predicted probabilities were also examined across the same four categories.

| Promised-days category | Actual late rate | Mean predicted probability |
|---|---:|---:|
| 3–10 days | 14.098% | 7.634% |
| 11–20 days | 3.644% | 13.084% |
| 21–30 days | 1.104% | 12.487% |
| Above 30 days | 0.000% | 5.932% |

The comparison revealed a mismatch between the model's average predicted probabilities and observed late-delivery rates.

The model underestimated the observed late rate in the 3–10-day category and overestimated it in the other three categories.

For August overall:

- Actual late-delivery rate: **6.188%**
- Mean predicted probability: **10.760%**
- Aggregate calibration gap: **+4.572 percentage points**

The positive gap indicates that the model's average predicted probability was higher than the observed late-delivery rate during August.

These findings provide additional evidence about model behaviour alongside the feature drift alert. They do not establish that feature drift alone caused the calibration gap.

## Testing

The project includes automated tests for the monitoring functionality, including:

- PSI calculation under a stable feature distribution.
- PSI calculation under a deliberately shifted distribution.
- Classification of monitoring results using the defined PSI thresholds.
- API input validation and prediction-related behaviour.

The monitoring tests also verify that deliberately introducing a distribution shift produces a substantially higher PSI value than a stable reference-like distribution.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Pydantic
- Joblib
- Pytest
- Httpx

## Project Scope and Limitations

This project focuses on prediction serving, threshold management, feature drift detection, and historical monitoring.

It does not implement:

- Automated model retraining.
- Production hosting or deployment infrastructure.
- Authentication and authorization.
- A graphical monitoring dashboard.
- Automated correction of prediction calibration.

PSI monitors `promised_days` rather than every model input feature. Consequently, the monitoring system provides a focused view of distribution changes, not a complete assessment of all possible sources of drift.

The historical backtest uses completed orders and their observed outcomes to evaluate the system retrospectively. In a live scoring environment, actual delivery outcomes would not be available immediately at prediction time.

## Conclusion

This project demonstrates how a machine-learning prediction model can be extended beyond generating predictions to include operational scoring and ongoing monitoring.

The historical backtest showed that the distribution of promised delivery days changed substantially at several points. The August 2018 investigation provided a particularly clear example: a large shift toward shorter promised delivery windows coincided with higher observed late-delivery rates in that category and a noticeable gap between predicted probabilities and actual outcomes.

The main lesson is that building a predictive model is only one part of a machine-learning system. Monitoring its incoming data and evaluating its behaviour over time are equally important for understanding whether it remains reliable.
