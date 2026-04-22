from typing import List, Dict


def format_flags_for_llm(flags: List[Dict]) -> str:
    """Converts flag list into a clean string for the LLM to reason over."""
    if not flags:
        return "No anomalies detected in this dataset."

    lines = [f"ANOMALY REPORT — {len(flags)} issue(s) found:\n"]
    for i, flag in enumerate(flags, 1):
        lines.append(
            f"{i}. [{flag['severity']}] Invoice {flag['invoice_id']} "
            f"— {flag['type']}\n   {flag['detail']}"
        )
    return "\n".join(lines)


def generate_report_header(total_invoices: int, total_flags: int, vendors: List[str]) -> str:
    """Creates a summary header for the report."""
    return (
        f"Dataset Summary:\n"
        f"  Total invoices analysed: {total_invoices}\n"
        f"  Total anomalies flagged: {total_flags}\n"
        f"  Unique vendors: {len(set(vendors))}\n"
    )