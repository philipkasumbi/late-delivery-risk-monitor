import numpy as np
import pandas as pd
import json

"""
a function that,
recieve reference data and current incoming data,
divide promised_days into four agreed bins,
calculate the percentage of orders in both datasets,
calculate each bin for both datasets,
calculate each bin's PSI contribution
sum the contributions and return overerall PSI
"""


def calculate_psi(reference_data,current_incoming_data):
    bins = [0,10,20,30,np.inf]
    labels = ["3-10","11-20","21-30","Above 30"]
    current_promised_days = []
    for feature in current_incoming_data:
        promised_day = feature["promised_days"]
        current_promised_days.append(promised_day)

    promised_days_binned = pd.cut(current_promised_days,bins=bins,labels=labels)
    counts = promised_days_binned.value_counts()
    current_percentage = counts/len(current_promised_days)
    current_shares = current_percentage.to_dict()

    reference_shares = {}
    for promised_days in reference_data["promised_days_groups"]:
        promised_days_bin = promised_days["promised_days_bins"]
        bin_percentage = (promised_days["percentage"]/100)
        reference_shares[promised_days_bin] = bin_percentage  

    # psi contribution
    bin_contribution = []
    epsilon = 0.0001 

    expected_shares = {
        key: value + epsilon for key,value in reference_shares.items()
    }

    actual_shares = {
        key: value + epsilon for key,value in current_shares.items()
    }
    expected_total = sum(expected_shares.values())
    actual_total = sum(actual_shares.values())

    for bin_label in expected_shares:
        expected = expected_shares[bin_label]/expected_total
        actual = actual_shares[bin_label]/actual_total
        contribution = (actual - expected) * np.log(actual/expected)
        bin_contribution.append(contribution)

    overall_psi = sum(bin_contribution)

    return overall_psi

with open("logs/prediction_logs.jsonl","r",encoding="utf-8") as file:
    data = [json.loads(line) for line in file]

bins = [0,10,20,30,np.inf]
labels = ["3-10","11-20","21-30","Above 30"] 

promised_dayss = [days["promised_days"] for days in data]
bin = pd.cut(promised_dayss,bins=bins,labels=labels)
print(bin.value_counts())
       
