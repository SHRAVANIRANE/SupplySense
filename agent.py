from langchain_community.llms import Ollama
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
import pandas as pd
import os

from tools.csv_loader import load_csv, df_to_summary_string
from tools.anomaly_tools import run_all_checks
from tools.report_tool import format_flags_for_llm, generate_report_header
from memory.vector_store import store_flags, search_memory, clear_memory

# ─── Global state ─────────────────────────────────────────────────────────────
# We store the loaded dataframe and flags here so tools can access them
# without needing to reload every time.
_state = {
    "df": None,
    "flags": [],
    "csv_filename": ""
}
# ─── TOOL DEFINITIONS ─────────────────────────────────────────────────────────

@tool
def tool_load_and_summarise(filepath: str) -> str:
    """
    Loads a CSV file of purchase orders and returns a summary.
    Input: the full file path to the CSV. Example: sample_data/purchases.csv
    SKIP this tool if the CSV is already loaded.
    """
    filepath = _clean_action_input(filepath)

    # ── GUARD: skip reload if already loaded ──────────────────────────
    if _state["df"] is not None:
        return (
            f"CSV '{_state['csv_filename']}' is already loaded with "
            f"{len(_state['df'])} invoices. "
            f"Use tool_run_anomaly_detection or tool_search_memory directly."
        )
    # ──────────────────────────────────────────────────────────────────

    if not os.path.exists(filepath):
        real_path = _state.get("tmp_csv_path", "")
        if real_path and os.path.exists(real_path):
            filepath = real_path
        else:
            for candidate in ["sample_data/purchases.csv", "purchases.csv"]:
                if os.path.exists(candidate):
                    filepath = candidate
                    break
            else:
                return f"File not found: '{filepath}'."

    try:
        df = load_csv(filepath)
        _state["df"] = df
        _state["tmp_csv_path"] = filepath
        _state["csv_filename"] = filepath.replace("\\", "/").split("/")[-1]
        clear_memory()
        summary = df_to_summary_string(df)
        return f"Loaded {len(df)} invoices from {_state['csv_filename']}.\n\n{summary}"
    except Exception as e:
        return f"Error loading file: {e}"


@tool
def tool_run_anomaly_detection(dummy_input: str = "") -> str:
    """
    Runs all anomaly checks on the loaded CSV.
    Input: any string, e.g. 'run' or leave blank.
    SKIP this tool if anomaly detection has already been run.
    """
    if _state["df"] is None:
        return "No CSV loaded. Call tool_load_and_summarise first."

    # ── GUARD: skip re-detection if already done ──────────────────────
    if _state["flags"]:
        return (
            f"Anomaly detection already completed. "
            f"{len(_state['flags'])} issues found. "
            f"Use tool_search_memory or tool_get_vendor_summary to answer questions."
        )
    # ──────────────────────────────────────────────────────────────────

    flags = run_all_checks(_state["df"])
    _state["flags"] = flags

    if flags:
        store_flags(flags, _state["csv_filename"])

    report = generate_report_header(
        total_invoices=len(_state["df"]),
        total_flags=len(flags),
        vendors=_state["df"]["vendor"].tolist()
    )
    report += "\n" + format_flags_for_llm(flags)
    return report


@tool
def tool_search_memory(query: str) -> str:
    """
    Searches past analysis results stored in memory to answer follow-up questions.
    Input: a natural language question about the flagged invoices.
    Use this when the user asks about specific vendors, invoice IDs, or anomaly types.
    """
    return search_memory(query, n_results=4)


@tool
def tool_get_vendor_summary(vendor_name: str) -> str:
    """
    Returns all invoices and any flags for a specific vendor.
    Input: the vendor name exactly as it appears in the data.
    """
    if _state["df"] is None:
        return "No CSV loaded."

    vendor_df = _state["df"][
        _state["df"]["vendor"].str.lower() == vendor_name.lower()
    ]

    if vendor_df.empty:
        # Try partial match
        vendor_df = _state["df"][
            _state["df"]["vendor"].str.lower().str.contains(vendor_name.lower())
        ]

    if vendor_df.empty:
        return f"No invoices found for vendor: {vendor_name}"

    lines = [f"All invoices from {vendor_name}:"]
    for _, row in vendor_df.iterrows():
        lines.append(
            f"  {row['invoice_id']}: {row['item']} | Qty {row['quantity']} | "
            f"${row['unit_price']} | {row['date']}"
        )

    # Add any flags for this vendor
    vendor_flags = [f for f in _state["flags"]
                    if f["invoice_id"] in vendor_df["invoice_id"].values]
    if vendor_flags:
        lines.append(f"\nFlags for {vendor_name}:")
        for flag in vendor_flags:
            lines.append(f"  ⚠ {flag['invoice_id']}: {flag['type']} — {flag['detail']}")

    return "\n".join(lines)


# ─── AGENT SETUP ──────────────────────────────────────────────────────────────

from langchain.agents.output_parsers import ReActSingleInputOutputParser
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.exceptions import OutputParserException
import re

class RobustReActParser(ReActSingleInputOutputParser):
    """
    Extended parser that handles Llama 3's tendency to collapse
    Action and Action Input onto one line.
    """
    def parse(self, text: str):
        # Fix 1: Handle Action: tool_name('input') on one line
        # Convert it to proper two-line format before parsing
        collapsed_pattern = r"Action:\s*(\w+)\s*\(['\"]?(.*?)['\"]?\)\s*$"
        fixed_text = re.sub(
            collapsed_pattern,
            lambda m: f"Action: {m.group(1)}\nAction Input: {m.group(2)}",
            text,
            flags=re.MULTILINE
        )

        # Fix 2: Handle Action: tool_name\n with no Action Input line
        # Insert a blank Action Input if missing
        if "Action:" in fixed_text and "Action Input:" not in fixed_text:
            fixed_text = fixed_text.replace(
                "\nThought:",
                "\nAction Input: \nThought:"
            )
            # If it's at the end of the text
            if not fixed_text.strip().endswith("Action Input:"):
                lines = fixed_text.strip().split("\n")
                if lines[-1].startswith("Action:"):
                    fixed_text = fixed_text.strip() + "\nAction Input: "

        try:
            return super().parse(fixed_text)
        except OutputParserException:
            # Last resort: try to extract Final Answer directly
            if "Final Answer:" in text:
                answer = text.split("Final Answer:")[-1].strip()
                return AgentFinish({"output": answer}, text)
            raise

def build_agent():
    """Builds and returns a LangChain ReAct AgentExecutor."""

    llm = Ollama(model="phi3:mini", temperature=0)

    tools = [
        tool_load_and_summarise,
        tool_run_anomaly_detection,
        tool_search_memory,
        tool_get_vendor_summary,
    ]

    # ReAct prompt — critical for agent reasoning quality
    react_prompt = PromptTemplate.from_template("""You are SupplySense, an expert procurement analyst AI.
Your job is to analyse purchase order data, detect anomalies, and answer questions.

You have access to these tools:
{tools}

STRICT OUTPUT FORMAT — follow this EXACTLY, one item per line, no deviations:

Thought: <your reasoning here>
Action: <tool name only — nothing else on this line>
Action Input: <input string only — nothing else on this line>
Observation: <filled by system>

Then repeat Thought/Action/Action Input/Observation as needed.
When done:
Thought: I now have enough information.
Final Answer: <your complete response>

CRITICAL RULES:
- Action must be ONLY the tool name. No parentheses. No quotes. No extra text.
- Action Input must be ONLY the input value. No parentheses. No quotes around it.
- Never combine Action and Action Input on the same line.
- Never write Action: tool_name('input') — this is WRONG.
- Correct example:
    Action: tool_load_and_summarise
    Action Input: sample_data/purchases.csv

Available tool names (copy exactly):
{tool_names}

Begin!

Question: {input}
{agent_scratchpad}""")

    agent = create_react_agent(llm, tools, react_prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=8,
        handle_parsing_errors=True
    )
    return executor


# ─── CONVENIENCE FUNCTION ─────────────────────────────────────────────────────

def run_analysis(csv_path: str, agent_executor) -> str:
    """
    Runs the full pipeline directly (no agent loop).
    Direct tool calls guarantee correct order and no wasted steps.
    The agent is reserved for follow-up Q&A only.
    """
    import os
    from tools.csv_loader import load_csv, df_to_summary_string
    from tools.anomaly_tools import run_all_checks
    from tools.report_tool import format_flags_for_llm, generate_report_header
    from memory.vector_store import store_flags, clear_memory
    from langchain_community.llms import Ollama
    from langchain_core.prompts import ChatPromptTemplate

    # Store path in state so follow-up tools can find it
    _state["tmp_csv_path"] = csv_path
    _state["csv_filename"] = csv_path.replace("\\", "/").split("/")[-1]

    # Step 1: Load CSV
    df = load_csv(csv_path)
    _state["df"] = df
    clear_memory()

    # Step 2: Run all anomaly checks
    flags = run_all_checks(df)
    _state["flags"] = flags
    if flags:
        store_flags(flags, _state["csv_filename"])

    # Step 3: Format the raw findings
    header = generate_report_header(
        total_invoices=len(df),
        total_flags=len(flags),
        vendors=df["vendor"].tolist()
    )
    flags_text = format_flags_for_llm(flags)
    raw_report = f"{header}\n{flags_text}"

    # Step 4: Single LLM call to write a professional summary
    llm = Ollama(model="phi3:mini", temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are SupplySense, a professional procurement analyst. "
         "Write clear, concise reports. Be specific about invoice IDs and vendors."),
        ("user",
         f"Here are the anomaly detection results:\n\n{raw_report}\n\n"
         f"Write a professional analysis report with:\n"
         f"1. A one-paragraph executive summary\n"
         f"2. Each flagged invoice with a one-sentence business risk explanation\n"
         f"3. Top 2 recommended actions for the procurement team\n"
         f"Be direct and specific. Use bullet points.")
    ])
    chain = prompt | llm
    llm_summary = chain.invoke({})

    return f"{raw_report}\n\n---\n\n**AI Analysis:**\n{llm_summary}"

def ask_followup(question: str, agent_executor) -> str:
    """
    Answers follow-up questions using memory only.
    Explicitly tells the agent NOT to reload the CSV or rerun detection.
    """
    if _state["df"] is not None and _state["flags"]:
        # Analysis is done — tell the agent exactly what state we're in
        flags_context = format_flags_for_llm(_state["flags"])
        prompt = (
            f"The purchase order analysis is COMPLETE. Do NOT call "
            f"tool_load_and_summarise or tool_run_anomaly_detection again.\n\n"
            f"Already detected anomalies:\n{flags_context}\n\n"
            f"Use tool_search_memory or tool_get_vendor_summary to get more detail, "
            f"then answer this question directly:\n\n{question}"
        )
    else:
        prompt = question

    result = agent_executor.invoke({"input": prompt})
    return result.get("output", "Could not answer.")
import re

def _clean_action_input(text: str) -> str:
    """
    Strips Llama 3's hallucinated additions from Action Input lines.
    Handles patterns like:
      'actual/path.csv' (assuming this is correct)
      "actual/path.csv" (some comment)
      actual/path.csv (with extra text)
    """
    # Remove surrounding quotes
    text = text.strip().strip("'\"")
    # Remove anything in parentheses at the end
    text = re.sub(r'\s*\(.*?\)\s*$', '', text).strip()
    # Remove trailing comments after space
    # e.g. "sample_data/purchases.csv assuming..." → "sample_data/purchases.csv"
    if ' ' in text and not text.startswith('{'):
        text = text.split(' ')[0].strip()
    return text