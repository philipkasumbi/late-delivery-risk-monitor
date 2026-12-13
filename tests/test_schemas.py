from app.schemas import OrderFeatures
import pytest
from pydantic import ValidationError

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

with pytest.raises(ValidationError) as exc_info:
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

assert "greater than 0" in str(exc_info.value)

print(order)