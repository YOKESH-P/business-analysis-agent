import json
import os
from typing import Any, Dict

import streamlit as st
from dotenv import load_dotenv

from graph import build_business_graph


def _merge_state(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def _check_env() -> str:
    missing = []
    if not os.getenv("ANTHROPIC_API_KEY"):
        missing.append("ANTHROPIC_API_KEY")
    if not os.getenv("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY")
    return ", ".join(missing)


def _render_agent_outputs(agent_outputs: Dict[str, Any]) -> None:
    with st.expander("Orchestrator Agent Output", expanded=False):
        st.json(agent_outputs.get("orchestrator", {}))

    with st.expander("Research Agent Output", expanded=False):
        st.json(agent_outputs.get("research", {}))

    with st.expander("Analysis Agent Output", expanded=False):
        st.json(agent_outputs.get("analysis", {}))

    with st.expander("Report Agent Output", expanded=False):
        report = agent_outputs.get("report", "")
        if report:
            st.markdown(report)
        else:
            st.info("No report output available.")


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Business Analysis Multi-Agent System", layout="wide")

    st.title("Business Analysis Multi-Agent System")
    st.write(
        "Analyze a business topic using coordinated Orchestrator, Research, Analysis, and Report agents."
    )

    missing_keys = _check_env()
    if missing_keys:
        st.error(f"Missing API keys in .env: {missing_keys}")
        st.stop()

    topic = st.text_input("Business Topic or Company Name", placeholder="Example: Tesla, OpenAI, Shopify")
    analyze_clicked = st.button("Analyze", type="primary")

    if analyze_clicked:
        if not topic.strip():
            st.warning("Please enter a business topic or company name.")
            st.stop()

        progress_placeholder = st.empty()
        progress_placeholder.info("Initializing workflow...")

        try:
            app_graph = build_business_graph()
            state: Dict[str, Any] = {
                "topic": topic.strip(),
                "tasks": [],
                "research_results": {},
                "analysis": {},
                "report": "",
                "agent_outputs": {},
                "errors": [],
            }

            for event in app_graph.stream(state):
                if not isinstance(event, dict):
                    continue
                for node_name, node_update in event.items():
                    pretty_name = f"{node_name.title()} Agent"
                    progress_placeholder.info(f"Working: {pretty_name}")
                    if isinstance(node_update, dict):
                        state = _merge_state(state, node_update)

            progress_placeholder.success("Analysis completed.")

            if state.get("errors"):
                st.error("Some steps reported issues:")
                for err in state["errors"]:
                    st.write(f"- {err}")

            st.subheader("Final Business Report")
            if state.get("report"):
                st.markdown(state["report"])
            else:
                st.warning("Report was not generated.")

            st.subheader("Agent Outputs")
            _render_agent_outputs(state.get("agent_outputs", {}))

            with st.expander("Raw Final State", expanded=False):
                st.code(json.dumps(state, indent=2, ensure_ascii=True), language="json")
        except Exception as exc:
            st.exception(exc)


if __name__ == "__main__":
    main()
