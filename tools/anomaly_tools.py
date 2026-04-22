import pandas as pd
from typing import List, Dict


def detect_duplicate_invoices(df: pd.DataFrame) -> List[Dict]:
    """
    Flags invoices that are exact or near-exact duplicates.
    Exact duplicate = same vendor + item + quantity + unit_price on same date.
    Near-duplicate = same vendor + item + quantity within 3 days.
    """
    flags = []

    # Exact duplicates
    exact_cols = ["vendor", "item", "quantity", "unit_price", "date"]
    duplicated_mask = df.duplicated(subset=exact_cols, keep=False)
    exact_dupes = df[duplicated_mask]
    for _, row in exact_dupes.iterrows():
        flags.append({
            "invoice_id": row["invoice_id"],
            "type": "EXACT_DUPLICATE",
            "detail": f"Exact duplicate: {row['vendor']} ordered {row['quantity']}x {row['item']} "
                      f"at ${row['unit_price']} on {row['date']}",
            "severity": "HIGH"
        })

    # Near-duplicates (same vendor + item + qty within 3 days)
    df_sorted = df.copy()
    df_sorted["date"] = pd.to_datetime(df_sorted["date"])
    df_sorted = df_sorted.sort_values("date")

    seen = []
    for _, row in df_sorted.iterrows():
        for prev in seen:
            if (prev["vendor"] == row["vendor"] and
                    prev["item"] == row["item"] and
                    prev["quantity"] == row["quantity"] and
                    abs((row["date"] - prev["date"]).days) <= 3):
                flags.append({
                    "invoice_id": row["invoice_id"],
                    "type": "NEAR_DUPLICATE",
                    "detail": f"Near-duplicate of {prev['invoice_id']}: same vendor/item/qty "
                              f"within {abs((row['date'] - prev['date']).days)} days",
                    "severity": "MEDIUM"
                })
        seen.append(row)

    return flags


def detect_price_spikes(df: pd.DataFrame, spike_multiplier: float = 2.0) -> List[Dict]:
    """
    Flags invoices where unit_price is more than spike_multiplier × median
    price for that item across all invoices.
    """
    flags = []
    for item, group in df.groupby("item"):
        if len(group) < 2:
            continue  # need at least 2 data points
        median_price = group["unit_price"].median()
        for _, row in group.iterrows():
            if row["unit_price"] > median_price * spike_multiplier:
                flags.append({
                    "invoice_id": row["invoice_id"],
                    "type": "PRICE_SPIKE",
                    "detail": f"{row['item']} from {row['vendor']}: price ${row['unit_price']} "
                              f"is {row['unit_price']/median_price:.1f}× the median "
                              f"(${median_price:.2f}) for this item",
                    "severity": "HIGH"
                })
    return flags


def detect_unusual_quantities(df: pd.DataFrame, z_threshold: float = 2.5) -> List[Dict]:
    """
    Flags invoices where quantity is statistically unusual for that item
    (more than z_threshold standard deviations from the mean).
    """
    flags = []
    for item, group in df.groupby("item"):
        if len(group) < 3:
            continue
        mean_qty = group["quantity"].mean()
        std_qty = group["quantity"].std()
        if std_qty == 0:
            continue
        for _, row in group.iterrows():
            z_score = abs(row["quantity"] - mean_qty) / std_qty
            if z_score > z_threshold:
                flags.append({
                    "invoice_id": row["invoice_id"],
                    "type": "UNUSUAL_QUANTITY",
                    "detail": f"{row['item']} from {row['vendor']}: quantity {row['quantity']} "
                              f"is {z_score:.1f} std devs from mean ({mean_qty:.0f}) for this item",
                    "severity": "MEDIUM"
                })
                
            if row["quantity"] > mean_qty * 5:
                flags.append({
                "invoice_id": row["invoice_id"],
                "type": "QUANTITY_SPIKE",
                "detail": f"{row['item']} from {row['vendor']}: quantity {row['quantity']} "
                      f"is extremely higher than average ({mean_qty:.0f})",
                "severity": "HIGH"
            })
    return flags


def run_all_checks(df: pd.DataFrame) -> List[Dict]:
    """Runs all anomaly checks and returns a combined, deduplicated list."""
    all_flags = []
    all_flags.extend(detect_duplicate_invoices(df))
    all_flags.extend(detect_price_spikes(df))
    all_flags.extend(detect_unusual_quantities(df))

    # Deduplicate by invoice_id + type
    seen = set()
    unique_flags = []
    for flag in all_flags:
        key = (flag["invoice_id"], flag["type"])
        if key not in seen:
            seen.add(key)
            unique_flags.append(flag)

    return unique_flags 