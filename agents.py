import json
from typing import Any, Dict, List, TypedDict

from langchain_anthropic import ChatAnthropic
from tavily import TavilyClient


class BusinessAnalysisState(TypedDict, total=False):
    topic: str
    tasks: List[str]
    research_results: Dict[str, Any]
    analysis: Dict[str, Any]
    report: str
    current_agent: str
    agent_outputs: Dict[str, Any]
    errors: List[str]


def _append_error(state: BusinessAnalysisState, message: str) -> List[str]:
    existing = state.get("errors", [])
    return [*existing, message]


def _safe_json_loads(text: str, fallback: Any) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return fallback


def _build_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-sonnet-4-6",
        temperature=0.2,
    )


def orchestrator_agent(state: BusinessAnalysisState) -> BusinessAnalysisState:
    topic = state.get("topic", "").strip()
    if not topic:
        return {
            "current_agent": "Orchestrator Agent",
            "errors": _append_error(state, "Topic is empty."),
        }

    try:
        llm = _build_llm()
        prompt = f"""
You are an Orchestrator Agent for business research.
Break the topic into 4 to 7 practical web research tasks.

Topic: {topic}

Return ONLY valid JSON with this exact schema:
{{
  "tasks": ["task 1", "task 2", "task 3"]
}}
"""
        response = llm.invoke(prompt)
        parsed = _safe_json_loads(response.content, {"tasks": []})
        tasks = parsed.get("tasks", []) if isinstance(parsed, dict) else []
        if not tasks:
            tasks = [
                f"Current market size and trend for {topic}",
                f"Major competitors of {topic}",
                f"Recent news, developments, and risks for {topic}",
                f"Customer segments and demand drivers for {topic}",
            ]

        new_outputs = {**state.get("agent_outputs", {}), "orchestrator": {"tasks": tasks}}
        return {
            "current_agent": "Orchestrator Agent",
            "tasks": tasks,
            "agent_outputs": new_outputs,
        }
    except Exception as exc:
        return {
            "current_agent": "Orchestrator Agent",
            "tasks": [],
            "errors": _append_error(state, f"Orchestrator error: {exc}"),
        }


def research_agent(state: BusinessAnalysisState) -> BusinessAnalysisState:
    tasks = state.get("tasks", [])
    if not tasks:
        return {
            "current_agent": "Research Agent",
            "research_results": {},
            "errors": _append_error(state, "No research tasks available."),
        }

    try:
        client = TavilyClient()
        research_payload: Dict[str, Any] = {}

        for task in tasks:
            try:
                result = client.search(query=task, max_results=5, include_answer=True)
                research_payload[task] = result
            except Exception as task_exc:
                research_payload[task] = {
                    "error": str(task_exc),
                    "results": [],
                }

        new_outputs = {**state.get("agent_outputs", {}), "research": research_payload}
        return {
            "current_agent": "Research Agent",
            "research_results": research_payload,
            "agent_outputs": new_outputs,
        }
    except Exception as exc:
        return {
            "current_agent": "Research Agent",
            "research_results": {},
            "errors": _append_error(state, f"Research error: {exc}"),
        }


def analysis_agent(state: BusinessAnalysisState) -> BusinessAnalysisState:
    topic = state.get("topic", "")
    research_results = state.get("research_results", {})
    if not research_results:
        return {
            "current_agent": "Analysis Agent",
            "analysis": {},
            "errors": _append_error(state, "No research results to analyze."),
        }

    try:
        llm = _build_llm()
        prompt = f"""
You are an Analysis Agent.
Use the research data below to produce:
1) SWOT analysis
2) Market position analysis
3) Key insights and patterns

Topic: {topic}
Research Data (JSON):
{json.dumps(research_results, ensure_ascii=True)}

Return ONLY valid JSON using this exact schema:
{{
  "swot": {{
    "strengths": ["..."],
    "weaknesses": ["..."],
    "opportunities": ["..."],
    "threats": ["..."]
  }},
  "market_position": {{
    "summary": "...",
    "competitive_landscape": ["..."],
    "positioning_statement": "..."
  }},
  "key_insights": ["...", "...", "..."]
}}
"""
        response = llm.invoke(prompt)
        parsed = _safe_json_loads(response.content, {})

        if not parsed:
            parsed = {
                "swot": {
                    "strengths": [],
                    "weaknesses": [],
                    "opportunities": [],
                    "threats": [],
                },
                "market_position": {
                    "summary": "Unable to parse market position from model output.",
                    "competitive_landscape": [],
                    "positioning_statement": "",
                },
                "key_insights": [],
            }

        new_outputs = {**state.get("agent_outputs", {}), "analysis": parsed}
        return {
            "current_agent": "Analysis Agent",
            "analysis": parsed,
            "agent_outputs": new_outputs,
        }
    except Exception as exc:
        return {
            "current_agent": "Analysis Agent",
            "analysis": {},
            "errors": _append_error(state, f"Analysis error: {exc}"),
        }


def report_agent(state: BusinessAnalysisState) -> BusinessAnalysisState:
    topic = state.get("topic", "")
    analysis = state.get("analysis", {})
    research_results = state.get("research_results", {})
    if not analysis:
        return {
            "current_agent": "Report Agent",
            "report": "",
            "errors": _append_error(state, "No analysis available to build report."),
        }

    try:
        llm = _build_llm()
        prompt = f"""
You are a Report Agent writing a professional business report in markdown.
Write a clear, concise report for the topic below.

Topic: {topic}
Analysis JSON:
{json.dumps(analysis, ensure_ascii=True)}
Research JSON:
{json.dumps(research_results, ensure_ascii=True)}

Required sections:
- Executive Summary
- Market Overview
- SWOT Analysis
- Key Insights
- Recommendations

Use markdown headings and bullet points where appropriate.
"""
        response = llm.invoke(prompt)
        report = str(response.content).strip()

        new_outputs = {**state.get("agent_outputs", {}), "report": report}
        return {
            "current_agent": "Report Agent",
            "report": report,
            "agent_outputs": new_outputs,
        }
    except Exception as exc:
        return {
            "current_agent": "Report Agent",
            "report": "",
            "errors": _append_error(state, f"Report error: {exc}"),
        }
