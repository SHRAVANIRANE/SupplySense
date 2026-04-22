import pandas as pd

# This is a plain function — we will wrap it as a LangChain tool in agent.py
def load_csv(filepath: str) -> pd.DataFrame:
    """Loads and validates the purchases CSV. Returns a DataFrame."""
    try:
        df = pd.read_csv(filepath)
        required_cols = {"invoice_id", "vendor", "item", "quantity", "unit_price", "date"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {missing}")
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
        df = df.dropna(subset=["quantity", "unit_price"])
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to load CSV: {e}")


def df_to_summary_string(df: pd.DataFrame) -> str:
    """Converts a DataFrame to a compact string the LLM can read."""
    lines = []
    for _, row in df.iterrows():
        lines.append(
            f"[{row['invoice_id']}] {row['vendor']} | {row['item']} | "
            f"Qty: {row['quantity']} | Price: ${row['unit_price']} | {row['date']}"
        )
    return "\n".join(lines)