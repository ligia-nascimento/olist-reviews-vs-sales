"""Data collection, cleaning and preparation for the public Olist e-commerce dataset.

Used by `reviews_vs_sales.ipynb`. Keeping these steps in functions makes the
notebook easier to read and the pipeline reusable.
"""
from __future__ import annotations

from pathlib import Path
import urllib.request

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/"

FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "categories": "product_category_name_translation.csv",
}

DATE_COLUMNS = {
    "orders": [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "items": ["shipping_limit_date"],
    "reviews": ["review_creation_date", "review_answer_timestamp"],
}


# --------------------------------------------------------------------------- #
# 1. Collection
# --------------------------------------------------------------------------- #
def download_data(folder: str | Path = "data/raw", force: bool = False) -> Path:
    """Download the public Olist CSVs from Olist's official GitHub repository.

    Files that already exist locally are skipped (cache) unless `force=True`.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for file_name in FILES.values():
        target = folder / file_name
        if target.exists() and not force:
            continue
        print(f"Downloading {file_name} ...")
        urllib.request.urlretrieve(BASE_URL + file_name, target)
    return folder


def load_data(folder: str | Path = "data/raw") -> dict[str, pd.DataFrame]:
    """Read every CSV into a dict of DataFrames, with dates already parsed."""
    folder = Path(folder)
    return {key: pd.read_csv(folder / name, parse_dates=DATE_COLUMNS.get(key)) for key, name in FILES.items()}


# --------------------------------------------------------------------------- #
# 2. Data quality assessment
# --------------------------------------------------------------------------- #
def quality_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per table: rows, columns, % missing cells and duplicated rows."""
    rows = []
    for name, df in tables.items():
        rows.append({
            "table": name,
            "rows": len(df),
            "columns": df.shape[1],
            "missing_cells_%": round(df.isna().mean().mean() * 100, 2),
            "columns_with_missing": int((df.isna().sum() > 0).sum()),
            "duplicated_rows": int(df.duplicated().sum()),
        })
    return pd.DataFrame(rows).set_index("table")


# --------------------------------------------------------------------------- #
# 3. Cleaning and processing
# --------------------------------------------------------------------------- #
def clean_reviews(reviews: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep one review per order.

    - The same `review_id` can appear on more than one order (one review shared by
      orders from the same basket). This is kept, since each order got the score.
    - Some orders have more than one review. Assumption: the most recent answer
      is the customer's final opinion.
    """
    log = {"reviews_start": len(reviews)}
    reviews = reviews.drop_duplicates()
    reviews = reviews.sort_values("review_answer_timestamp").drop_duplicates("order_id", keep="last")
    reviews["has_comment"] = reviews["review_comment_message"].fillna("").str.strip().ne("")
    log["reviews_end"] = len(reviews)
    return reviews, log


def clean_products(products: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    """Fix column typos, fill missing categories and add English category names."""
    products = products.rename(columns={
        "product_name_lenght": "product_name_length",
        "product_description_lenght": "product_description_length",
    })
    products["product_category_name"] = products["product_category_name"].fillna("no_category")
    translation = dict(zip(categories["product_category_name"], categories["product_category_name_english"]))
    english = products["product_category_name"].map(translation).fillna(products["product_category_name"])
    products["category"] = english.str.replace("_", " ").str.capitalize()
    return products


def clean_orders(orders: pd.DataFrame, start="2017-01-01", end="2018-09-01") -> tuple[pd.DataFrame, dict]:
    """Keep orders that count as sales and create delivery features.

    Assumptions:
    - A "sale" is an order with status `delivered` (canceled and unavailable
      orders generated no revenue; the others had not reached the customer).
    - Period: Jan 2017 to Aug 2018, the months with complete volume. 2016 has
      very few orders and Sep-Oct 2018 are incomplete.
    - Inconsistent dates (delivered before purchase) are removed.
    """
    log = {"orders_start": len(orders)}
    orders = orders[orders["order_status"] == "delivered"].copy()
    log["after_status_delivered"] = len(orders)

    orders = orders[(orders["order_purchase_timestamp"] >= start) & (orders["order_purchase_timestamp"] < end)]
    log["after_period_filter"] = len(orders)

    orders = orders.dropna(subset=["order_delivered_customer_date"])
    orders = orders[orders["order_delivered_customer_date"] >= orders["order_purchase_timestamp"]]
    log["after_consistent_dates"] = len(orders)

    orders["delivery_days"] = (orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]).dt.days
    orders["days_late"] = (orders["order_delivered_customer_date"] - orders["order_estimated_delivery_date"]).dt.days
    orders["is_late"] = orders["days_late"] > 0
    orders["month"] = orders["order_purchase_timestamp"].dt.to_period("M")
    return orders, log


def build_tables(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run the whole cleaning pipeline and return (orders, items, log)."""
    reviews, log_reviews = clean_reviews(tables["reviews"])
    orders, log_orders = clean_orders(tables["orders"])
    products = clean_products(tables["products"], tables["categories"])

    orders = orders.merge(tables["customers"][["customer_id", "customer_unique_id", "customer_state"]],
                          on="customer_id", how="left")
    orders = orders.merge(reviews[["order_id", "review_score", "review_creation_date", "has_comment",
                                   "review_comment_message"]], on="order_id", how="left")

    items = tables["items"].merge(
        orders[["order_id", "order_purchase_timestamp", "month", "review_score",
                "review_creation_date", "days_late", "is_late", "customer_unique_id"]],
        on="order_id", how="inner",
    )
    items = items.merge(products[["product_id", "category", "product_photos_qty"]], on="product_id", how="left")
    log = {**log_reviews, **log_orders, "items_sold": len(items)}
    return orders, items, log


def iqr_mask(series: pd.Series, k: float = 3.0) -> pd.Series:
    """Boolean mask: True for values inside [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return series.between(q1 - k * iqr, q3 + k * iqr)
