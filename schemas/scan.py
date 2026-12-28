# backend/schemas/scan.py
from datetime import date
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class PageImage(BaseModel):
    image: str = Field(..., min_length=100, max_length=6_000_000)  # base64, about 4.5 MB
    mime_type: Literal["image/jpeg", "image/png", "image/webp"] = "image/jpeg"


class PageRow(BaseModel):
    sale_date: Optional[date] = None  # When the page has more than one day; else the page date
    written: Optional[str] = Field(None, max_length=200)  # The name in the notebook, sent only once checked: it is remembered
    customer_id: Optional[int] = None
    customer_name: str = Field(..., min_length=1, max_length=200)
    jars: int = Field(0, ge=0, le=1000)  # 0: payment only
    own_jars: int = Field(0, ge=0)
    price: Optional[float] = Field(None, ge=0, allow_inf_nan=False)
    paid: float = Field(0, ge=0, allow_inf_nan=False)
    allow_duplicate: bool = False


class PageSave(BaseModel):
    key: str = Field(..., min_length=10, max_length=60)  # Made by the app, so a page sent twice is saved once
    page_date: date
    rows: List[PageRow] = Field(..., min_length=1, max_length=100)
