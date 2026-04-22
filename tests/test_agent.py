import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import build_agent, run_analysis, ask_followup, _state

CSV_PATH = "sample_data/purchases.csv"

print("Building agent...")
agent = build_agent()

print("\n=== ANALYSIS (direct pipeline) ===")
report = run_analysis(CSV_PATH, agent)
print(report)

print("\n=== FOLLOW-UP 1: Beta Corp ===")
print(ask_followup("Why is Beta Corp flagged and what is the business risk?", agent))

print("\n=== FOLLOW-UP 2: Alpha Supplies quantity ===")
print(ask_followup("Which invoice from Alpha Supplies has an unusual quantity?", agent))

print("\n=== FOLLOW-UP 3: Highest risk ===")
print(ask_followup("Which vendor poses the highest risk and why?", agent))