from __future__ import annotations
from pathlib import Path
import streamlit as st

from forgeai.cli import run_factory
from forgeai.config import ForgeConfig
from forgeai.llm import OpenAICompatibleClient
from forgeai.runner import GenericAgentRunner, load_agent_definition

st.set_page_config(page_title="ForgeAI — Agent Factory", layout="wide")
st.title("ForgeAI — The Agent That Builds Agents")
st.caption("OceanAI Jr. GenAI Engineer Assignment | Autonomous Agent Generation, QA Evaluation & Targeted Optimization")

with st.sidebar:
    st.header("Model Configuration")
    base_url = st.text_input("OpenAI-Compatible Base URL", value="http://localhost:11434/v1")
    model = st.text_input("Generator / Agent Model", value="llama3.1:8b")
    judge_model = st.text_input("Judge Model (optional)", value="gemma4:12b")
    api_key = st.text_input("API Key", value="ollama", type="password")
    mock_mode = st.checkbox("Offline Deterministic Mode (--mock)", value=True)

tab_factory, tab_chat = st.tabs(["1. ForgeAI Factory", "2. Generic Agent Chat Runner"])

with tab_factory:
    brief = st.text_area(
        "One-Paragraph Brief",
        value="I need an assistant for crewing officers that answers maritime crew leave, repatriation, and shore-rotation eligibility questions relative to today's date using our CBA and rotation handbook.",
        height=100,
    )
    docs_dir = st.text_input("Document Folder Path", value="demos/demo1_crew_leave/docs")
    out_dir = st.text_input("Artifact Output Directory", value="artifacts/ui_run")

    if st.button("Run ForgeAI Pipeline", type="primary"):
        cfg = ForgeConfig(
            base_url=base_url, api_key=api_key, model=model, judge_model=judge_model, mock_mode=mock_mode
        )
        with st.spinner("Running Intake -> Groundability -> Generator -> Eval Gen -> Critic-Optimizer..."):
            summary = run_factory(brief=brief, docs_dir=docs_dir, out_dir=out_dir, config=cfg, unattended=True)
        st.success(f"Built `{summary['agent_name']}` | Pass Rate: {summary['initial_pass_rate']:.1%} -> {summary['final_pass_rate']:.1%}")
        st.json(summary)
        report_file = Path(out_dir) / "quality_report.md"
        if report_file.exists():
            st.markdown(report_file.read_text(encoding="utf-8"))

with tab_chat:
    agent_path = st.text_input("Agent Definition Path", value="artifacts/demo1_crew_leave/agent_definition.yaml")
    chat_docs = st.text_input("Agent Document Folder", value="demos/demo1_crew_leave/docs")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_q := st.chat_input("Ask your generated agent a question..."):
        st.session_state.messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        cfg = ForgeConfig(base_url=base_url, api_key=api_key, model=model, mock_mode=mock_mode)
        agent_def = load_agent_definition(agent_path)
        runner = GenericAgentRunner(agent_def, chat_docs, OpenAICompatibleClient(cfg))
        res = runner.answer(user_q)

        reply_md = res.answer
        if res.tools_called:
            reply_md += f"\n\n*Tools invoked:* `{', '.join(res.tools_called)}`"
        st.session_state.messages.append({"role": "assistant", "content": reply_md})
        with st.chat_message("assistant"):
            st.markdown(reply_md)
