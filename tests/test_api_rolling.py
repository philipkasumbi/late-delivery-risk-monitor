import httpx
import random

for _ in range(250):
    n_items = random.randint(1,21)
    n_sellers = random.randint(1,n_items)
    # simarly to the reference distribution
    # promised_days_bins = random.choices(["3-10","11-20","21-30","Above 30"],[1.34,26.11,51.56,20.99],k=1)

    # deliberate distrubution shift
    promised_days_bins = random.choices(["3-10","11-20","21-30","Above 30"],[30,30,25,15],k=1)
    if promised_days_bins[0] == "Above 30":
        promised_days_bins[0] = "31-200"
        days_range = promised_days_bins[0].split("-")
    else:
        days_range = promised_days_bins[0].split("-")

    order_feature = {
    "order_id": "string",
    "promised_days": random.randint(int(days_range[0]),int(days_range[1])),
    "n_items": n_items,
    "n_sellers": n_sellers,
    "total_freight": random.uniform(0,1002.29),
    "total_price": random.uniform(0.85,13440.0),
    "total_weight_g": random.uniform(2,184400),
    "dist": random.uniform(0,5000)
    }   

    response = httpx.post("http://127.0.0.1:8000/predict",json=order_feature)

    print("order successifully created!")


