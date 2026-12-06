from pydantic import BaseModel,Field,model_validator,ConfigDict
from typing import Optional,Literal

class OrderFeatures(BaseModel):
    order_id: Optional[str] = None
    promised_days: int = Field(ge=0,le=200)
    n_items: int = Field(ge=1)
    n_sellers: int = Field(ge=1)
    total_freight: float = Field(ge=0,allow_inf_nan=False)
    total_price: float = Field(gt=0,allow_inf_nan=False)
    total_weight_g: Optional[float] = Field(default=None, ge=0,allow_inf_nan=False)
    dist: Optional[float] = Field(default=None, ge=0, le=5000,allow_inf_nan=False)
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def check_sellers(self):
        if self.n_sellers > self.n_items:
            raise ValueError("n_sellers cannot exceed n_items")
        return self 

class PredictionResponse(BaseModel):    
    late_probability: float = Field(ge=0,le=1)
    flagged: bool
    cutoff_used: float
    cutoff_source: Literal["reference","rolling"]
    model_version: str



