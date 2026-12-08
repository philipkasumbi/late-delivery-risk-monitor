import httpx
import random

for _ in range(97):
    n_items = random.randint(1,21)
    n_sellers = random.randint(1,n_items)

    order_feature = {
    "order_id": "string",
    "promised_days": random.randint(0,200),
    "n_items": n_items,
    "n_sellers": n_sellers,
    "total_freight": random.uniform(0,1002.29),
    "total_price": random.uniform(0.85,13440.0),
    "total_weight_g": random.uniform(2,184400),
    "dist": random.uniform(0,5000)
    }   

    response = httpx.post("http://127.0.0.1:8000/predict",json=order_feature)

    print(response)

