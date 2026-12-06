from app.schemas import OrderFeatures

order = OrderFeatures(
    order_id="ORDER_001",
    promised_days= 15,
    n_items=2,
    n_sellers=1,
    total_freight=25.50,
    total_price=100.00,
    total_weight_g=450.0,
    dist=1200.0
)
bad_order = OrderFeatures(
    order_id="ORDER_001",
    promised_days= 25,
    n_items=2,
    n_sellers=1,
    total_freight=25.50,
    total_price=0,
    total_weight_g=None,
    dist=1200.0,
)


print(order)
print(bad_order)
