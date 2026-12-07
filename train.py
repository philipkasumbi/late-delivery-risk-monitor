import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
import joblib
from sklearn.metrics import average_precision_score,precision_score,recall_score
import numpy as np
import json
from sklearn.base import clone
import statistics

path = "C:/Users/kasum/Desktop/olist-project/data/processed/modelling_table.csv"

data = pd.read_csv(path)

# print(data.shape)
# print(data.columns)

data["order_purchase_timestamp"] = pd.to_datetime(data["order_purchase_timestamp"])


data["month_year"] = pd.to_datetime(data["month_year"])
# print(data["month_year"].head)
# print(data.dtypes)

data_sorted = data.sort_values("order_purchase_timestamp").reset_index(drop=True)

# print(data_sorted["month_year"].is_monotonic_increasing)

train_data = data_sorted[(data_sorted["month_year"] >= "2016-09-01") & (data_sorted["month_year"] < "2018-06-01" )]
test_data = data_sorted[data_sorted["month_year"] >= "2018-06-01"]

# train data
X_train = train_data[["promised_days","n_items","n_sellers","total_freight","total_price","total_weight_g","dist","weight_missing"]]
y_train = train_data["is_late"]

# test_data
X_test = test_data[["promised_days","n_items","n_sellers","total_freight","total_price","total_weight_g","dist","weight_missing"]]
y_test = test_data["is_late"]


# model fitting
model = HistGradientBoostingClassifier(
    random_state=42,
    early_stopping= False,
    learning_rate=0.05,
    max_depth= 3,
    min_samples_leaf= 20
)

model.fit(X_train,y_train)

joblib.dump(model,filename="artifacts/late_delivery_model.joblib")

loaded_model = joblib.load("artifacts/late_delivery_model.joblib")

test_probabilities = loaded_model.predict_proba(X_test)[:,1]

average_precision = average_precision_score(y_test,test_probabilities)

# Reference data for drift monitoring
"""
Training prediction scores
promised-days distrubution
feature reference distrubution
"""

training_scores = loaded_model.predict_proba(X_train)[:,1]

bins = [0,10,20,30,np.inf]
labels = ["3-10","11-20","21-30","Above 30"]

train_data["promised_days_bins"] = pd.cut(train_data["promised_days"],bins=bins, labels=labels)

grand_total = train_data["order_id"].count()

promised_days_groups = train_data.groupby("promised_days_bins").agg(
    order_count = ("order_id","size"),
    percentage = ("order_id", lambda x: x.count()/grand_total * 100)
).reset_index().to_dict(orient="records")

# continous feature reference distrubution
total_freight_deciles_values = (train_data["total_freight"].quantile(np.arange(0.1,1.0,0.1))).to_dict()
total_price_deciles_values = (train_data["total_price"].quantile(np.arange(0.1,1.0,0.1))).to_dict()
total_weight_deciles_values = (train_data["total_weight_g"].quantile(np.arange(0.1,1.0,0.1))).to_dict()
total_distance_deciles_values = (train_data["dist"].quantile(np.arange(0.1,1.0,0.1))).to_dict()

continous_feature_bins = {
    "total_freight":total_freight_deciles_values,
    "total_price":total_price_deciles_values,
    "total_weight_g":total_weight_deciles_values,
    "dist":total_distance_deciles_values
}

percentage_n_items = (len(train_data[train_data["n_items"] > 1])/len(train_data)*100)
percentage_n_sellers = (len(train_data[train_data["n_sellers"] > 1])/len(train_data)*100)

multi_value_shares = {
    "n_items_gt1":percentage_n_items,
    "n_sellers_gt1":percentage_n_sellers
}

# percentage of orders with missing weight and mising distance 
dist_missing = len(train_data[train_data["dist"].isna()])/len(train_data) * 100 
total_weight_g_missing = len(train_data[train_data["total_weight_g"].isna()])/len(train_data) * 100 

missing_value_shares = {
    "dist_missing":dist_missing,
    "total_weight_g_missing":total_weight_g_missing
}

# Training minimum and maximum values 
feature_ranges = {
    "promised_days":{
        "min":int(train_data["promised_days"].min()),
        "max":int(train_data["promised_days"].max())
    },
    "n_items":{
        "min": int(train_data["n_items"].min()),
        "max":int(train_data["n_items"].max())
    },
    "n_sellers":{
        "min":int(train_data["n_sellers"].min()),
        "max":int(train_data["n_sellers"].max())
    },
    "total_freight":{
        "min":float(train_data["total_freight"].min()),
        "max":float(train_data["total_freight"].max())
    },
    "total_price":{
        "min":float(train_data["total_price"].min()),
        "max":float(train_data["total_price"].max())
    },
    "total_weight_g":{
        "min":float(train_data["total_weight_g"].min()),
        "max":float(train_data["total_weight_g"].max())
    },
    "dist":{
        "min":float(train_data["dist"].min()),
        "max":float(train_data["dist"].max())
    },
    
}


# establish the alert cutoff
oof_probs = np.load("artifacts/oof_probs.npy")

# choose the flagging budget
oof_true = np.load("artifacts/oof_true.npy")

cutoff_10 = np.quantile(oof_probs,0.90)
# print(cutoff_10)
# the cut off is 0.0992157531052796

oof_flags_10 = (oof_probs >= cutoff_10).astype(int)

# precision at 10% flagging budget
precision_10 = precision_score(oof_true,oof_flags_10)
recall_10 = recall_score(oof_true,oof_flags_10)

budget_10 = pd.DataFrame({
    "Metric":["Flagging budget","Precision","Recall"],
    "Result":["10%","14.33%","17.60%"]
})
# print(budget_10)

cutoff_20 = np.quantile(oof_probs,0.80)
oof_flags_20 = (oof_probs >= cutoff_20).astype(int)
precision_20 = precision_score(oof_true,oof_flags_20)
recall_20 = recall_score(oof_true,oof_flags_20)


budget_20 = pd.DataFrame({
    "Metric":["Flagging budget","Precision","Recall"],
    "Result":["20%","12.74%","30.85%"]
})
# print(budget_20)

cutoff_30 = np.quantile(oof_probs,0.70)
oof_flags_30 = (oof_probs >= cutoff_30).astype(int)
precision_30 = precision_score(oof_true,oof_flags_30)
recall_30 = recall_score(oof_true,oof_flags_30)

budget_30 = pd.DataFrame({
    "Metric":["Flagging budget","Precision","Recall"],
    "Result":["30%","13.30%","48.32%"]
})
# print(budget_30)


# timeseriessplit 
tscv = TimeSeriesSplit(n_splits=5)

Ratios = []
precision_values_10 = []
recall_values_10 = []
lift_values_10 = []

precision_values_20 = []
recall_values_20 = []
lift_values_20 = []

precision_values_30 = []
recall_values_30 = []
lift_values_30 = []

fold_cutoffs = []

for train,validation in tscv.split(X_train):
    X_training_fold = X_train.iloc[train]
    X_validation_fold = X_train.iloc[validation]
    y_training_fold = y_train.iloc[train]
    y_validation_fold = y_train.iloc[validation]

    fold_model = clone(model)
    fold_model.fit(X_training_fold,y_training_fold)
    y_validation_fold_prediction = fold_model.predict_proba(X_validation_fold)[:,1]
    avp = (average_precision_score(y_validation_fold,y_validation_fold_prediction)) * 100
    actual_late_rate = (y_validation_fold.mean()) * 100
    ratio = avp/actual_late_rate
    Ratios.append(ratio)

    cutoff_10 = int(np.ceil(0.10 * len(y_validation_fold_prediction)))
    top_indices = np.argsort(y_validation_fold_prediction)[-cutoff_10:]
    oof_flags_10= np.zeros(len(y_validation_fold_prediction),dtype=int)
    oof_flags_10[top_indices] = 1 
    precision_10 = round((precision_score(y_validation_fold,oof_flags_10)) * 100,4)
    recall_10 = round((recall_score(y_validation_fold,oof_flags_10)) * 100,4)
    lift_10 = precision_10/actual_late_rate
    flagged_10 = oof_flags_10.mean() * 100

    cutoff_20 = int(np.ceil(0.20 * len(y_validation_fold_prediction)))
    top_indices = np.argsort(y_validation_fold_prediction)[-cutoff_20:]
    oof_flags_20= np.zeros(len(y_validation_fold_prediction),dtype=int)
    oof_flags_20[top_indices] = 1
    precision_20 = (precision_score(y_validation_fold,oof_flags_20)) * 100
    recall_20 = (recall_score(y_validation_fold,oof_flags_20)) * 100
    lift_20 = precision_20/actual_late_rate
    flagged_20 = oof_flags_20.mean() * 100

    cutoff_30 = int(np.ceil(0.30 * len(y_validation_fold_prediction)))
    top_indices = np.argsort(y_validation_fold_prediction)[-cutoff_30:]
    oof_flags_30= np.zeros(len(y_validation_fold_prediction),dtype=int)
    oof_flags_30[top_indices] = 1
    precision_30 = (precision_score(y_validation_fold,oof_flags_30)) * 100
    recall_30 = (recall_score(y_validation_fold,oof_flags_30)) * 100
    lift_30 = precision_30/actual_late_rate
    flagged_30 = oof_flags_30.mean() * 100

    precision_values_10.append(precision_10)
    precision_values_20.append(precision_20)
    precision_values_30.append(precision_30)

    recall_values_10.append(recall_10)
    recall_values_20.append(recall_20)
    recall_values_30.append(recall_30)

    lift_values_10.append(lift_10)
    lift_values_20.append(lift_20)
    lift_values_30.append(lift_30)

    fold_cutoff = np.quantile(y_validation_fold_prediction,0.80)
    fold_cutoffs.append(fold_cutoff)

    print(f"Train:{len(X_training_fold)}",f"Validation: {len(X_validation_fold)}",f"Average Precision: {avp:.3f}",f"Lift: {ratio:.3f}",f"Actual Late rate: {actual_late_rate:.3f}")
    
    budget = pd.DataFrame({
        "Flagging budget": ["10%","20%","30%"],
        "Precision":[precision_10,precision_20,precision_30],
        "Recall":[recall_10,recall_20,recall_30],
        "Lift":[lift_10,lift_20,lift_30],
        "Flagged":[flagged_10,flagged_20,flagged_30]
    })
    print(budget)

# mean precision at 10%,20%,30% across the five folds 
mean_precision_values_10 = statistics.mean(precision_values_10)
mean_precision_values_20 = statistics.mean(precision_values_20)
mean_precision_values_30 = statistics.mean(precision_values_30)

# mean recall at 10%,20%,30% across the five folds 
mean_recall_values_10 = statistics.mean(recall_values_10)
mean_recall_values_20 = statistics.mean(recall_values_20)
mean_recall_values_30 = statistics.mean(recall_values_30)

# mean lift at 10%,20%,30% across the five folds 
mean_lift_values_10 = statistics.mean(lift_values_10)
mean_lift_values_20 = statistics.mean(lift_values_20)
mean_lift_values_30 = statistics.mean(lift_values_30)

# precision standard deviation at 10%,20%,30% across the five folds 
std_precision_values_10 = np.std(precision_values_10,ddof=1)
std_precision_values_20 = np.std(precision_values_20,ddof=1)
std_precision_values_30 = np.std(precision_values_30,ddof=1)

# recall standard deviation at 10%,20%,30% across the five folds 
std_recall_values_10 = np.std(recall_values_10,ddof=1)
std_recall_values_20 = np.std(recall_values_20,ddof=1)
std_recall_values_30 = np.std(recall_values_30,ddof=1)

#lift standard deviation at 10%,20%,30% across the five folds 
std_lift_values_10 = np.std(lift_values_10,ddof=1)
std_lift_values_20 = np.std(lift_values_20,ddof=1)
std_lift_values_30 = np.std(lift_values_30,ddof=1)

mean_std_budget = pd.DataFrame({
        "Flagging budget": ["10%","20%","30%"],
        "Mean Precision":[mean_precision_values_10,mean_precision_values_20,mean_precision_values_30],
        "Mean Recall":[mean_recall_values_10,mean_recall_values_20,mean_recall_values_30],
        "Mean Lift":[mean_lift_values_10,mean_lift_values_20,mean_lift_values_30],
        "Precision Std":[std_precision_values_10,std_precision_values_20,std_precision_values_30],
        "Recall Std":[std_recall_values_10,std_recall_values_20,std_recall_values_30],
        "Lift Std":[std_lift_values_10,std_lift_values_20,std_lift_values_30]
    })

print(mean_std_budget)

# precision decreases as budget increases
# recall increases as the budget increases
# all three budgets outperform random selection on average 
# does 30% precision remain close to 10%? no, diffrence of 3.68%


# median reference cutoff
# 80th percentile score in each of the 5 validation folds 
starting_cutoff = np.median(fold_cutoffs)


# reference data 
reference_data = {
    "feature_ranges":feature_ranges,
    "promised_days_groups":promised_days_groups,
    "continous_feature_bins":continous_feature_bins,
    "multi_value_shares":multi_value_shares,
    "missing_value_shares":missing_value_shares,
    "reference_cutoff":float(starting_cutoff),
    "model_version":"1.0.0"
}

np.save("artifacts/training_scores.npy",training_scores)

with open("artifacts/reference_data.json","w",encoding="utf-8") as f:
    json.dump(reference_data,f,indent=4)


with open("artifacts/reference_data.json","r",encoding="utf-8") as file:
    loaded_references = json.load(file)

# print(loaded_references.keys())
print(average_precision)
