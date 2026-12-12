import pandas as pd 
import joblib
import json
import numpy as np
from app.monitoring import calculate_psi


# load historical data 
path = "C:/Users/kasum/Desktop/olist-project/data/processed/modelling_table.csv"
data = pd.read_csv(path)


# sort data chronoligacally
data["order_purchase_timestamp"] = pd.to_datetime(data["order_purchase_timestamp"])
data["month_year"] = pd.to_datetime(data["month_year"])
sorted_data = data.sort_values(by="order_purchase_timestamp")

# print(sorted_data["order_purchase_timestamp"].is_monotonic_increasing)

x_data = sorted_data[["promised_days","n_items","n_sellers","total_freight","total_price","total_weight_g","dist","weight_missing"]]
y_data = sorted_data["is_late"]
monthly_orders = sorted_data["month_year"]


# load trained model
loaded_model = joblib.load("artifacts/late_delivery_model.joblib")


# loaded reference data
with open("artifacts/reference_data.json","r",encoding="utf")as file:
    reference_data = json.load(file)


feature_window = []
feature_window_size = 500
score_window = []
score_window_size = 100
monthly_results = []

reference_cutoff = reference_data["reference_cutoff"]

monthly_psi = {}

for row in x_data.iterrows():
    x_row = row[1].to_frame().T
    prediction = loaded_model.predict_proba(x_row)[0,1]
    if len(score_window) < score_window_size:
        flagged = prediction > reference_cutoff
        cutoff_used = reference_cutoff
        cutoff_source = "reference"
        score_window.append(prediction)

    else:
        rolling_cutoff = np.percentile(score_window,80)
        flagged = prediction > rolling_cutoff
        cutoff_used = rolling_cutoff
        cutoff_source = "rolling"
        score_window.append(prediction)
        score_window.pop(0)
          

    if len(feature_window) < feature_window_size: 
        feature_record = row[1].to_dict()
        feature_window.append(feature_record)
    else:
        feature_record = row[1].to_dict()
        feature_window.append(feature_record)
        feature_window.pop(0)

    
    order_location = sorted_data.loc[row[0]]

    month = order_location["order_purchase_timestamp"].strftime("%Y-%m")
    monthly_psi[month] =calculate_psi(reference_data,feature_window)

    monthly_results.append({
        "month": order_location["order_purchase_timestamp"].strftime("%Y-%m"),
        "actual_outcome": order_location["is_late"],
        "predicted_probability":prediction,
        "flagged": flagged,
        "cutoff_used": cutoff_used,
        "cutoff_source": cutoff_source
    })

august_promised_days = [
    feature["promised_days"] for feature in feature_window
]

bins = [0,10,20,30,np.inf]
labels = ["3-10","11-20","21-30","Above 30"]

august_binned = pd.cut(august_promised_days,bins=bins,labels=labels)

august_distribution = (
    august_binned.value_counts().sort_index() / len(august_binned) * 100
)

print(august_distribution)
    
monthly_results_df = pd.DataFrame(monthly_results)
sorted_data = sorted_data.copy()
sorted_data["predicted_probability"] = (monthly_results_df["predicted_probability"].values)
monthly_groups = monthly_results_df.groupby("month")
monthly_summary = []

for month, group in monthly_groups:
    total_orders = len(group)
    actual_late_rate = group["actual_outcome"].mean()
    mean_probability = group["predicted_probability"].mean()
    flag_rate = group["flagged"].mean()
    precision = group.loc[group["flagged"],"actual_outcome"].mean()
    recall = group.loc[group["actual_outcome"]==1,"flagged"].mean()
    result = {
        "total_orders": total_orders,
        "actual_late_rate":actual_late_rate,
        "mean_probability":mean_probability,
        "flag_rate":flag_rate,
        "precision":precision,
        "recall":recall,
        "psi": monthly_psi[month]
    }
    monthly_summary.append(result)

monthly_summary_df = pd.DataFrame(monthly_summary)

print(monthly_summary_df)


august_data = sorted_data[sorted_data["month_year"]==pd.Timestamp("2018-08-01")].copy()

august_data["promised_days_group"] = pd.cut(august_data["promised_days"],bins=[0,10,20,30,np.inf],labels=["3-10","11-20","21-30","Above 30"])

august_analysis = august_data.groupby("promised_days_group",observed=False).agg(
    total_orders = ("is_late","count"),
    late_rate = ("is_late","mean"),
    mean_probability =("predicted_probability","mean")
)

august_analysis["late_rate"] *= 100

print(august_analysis)
print(len(august_data))
print(len(sorted_data),len(monthly_results_df))