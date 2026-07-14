
import os
import uuid
from datetime import datetime

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="TaskFlow Support AI — Tester", page_icon="🎫", layout="wide")

st.title("🎫 TaskFlow AI Support Ticket System — Test Console")

# ---------- Session state ----------
if "session_id" not in st.session_state:
    st.session_state.session_id = ""
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []

# ---------- Sidebar: session controls ----------
with st.sidebar:
    st.header("Session")

    if st.button("🆕 Start New Session"):
        st.session_state.session_id = f"SESSION-{uuid.uuid4().hex[:8].upper()}"
        st.session_state.chat_log = []
        st.success(f"New session: {st.session_state.session_id}")

    session_input = st.text_input("Session ID", value=st.session_state.session_id)
    if session_input:
        st.session_state.session_id = session_input

    st.divider()

    if st.button("📜 Load History") and st.session_state.session_id:
        try:
            resp = requests.get(
                f"{BACKEND_URL}/api/v1/support/sessions/{st.session_state.session_id}",
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                st.session_state.chat_log = data.get("turns", [])
                st.success(f"Loaded {len(st.session_state.chat_log)} turn(s).")
            elif resp.status_code == 404:
                st.warning("No history found for this session yet.")
            else:
                st.error(f"Error {resp.status_code}: {resp.text}")
        except requests.RequestException as exc:
            st.error(f"Could not reach backend: {exc}")

    st.divider()
    st.caption(f"Backend: {BACKEND_URL}")

    with st.expander("ℹ️ How this works"):
        st.markdown(
            """
            - No RAG / embeddings — the full FAQ set is passed to the LLM directly.
            - Max **3** generation attempts before escalation.
            - Human review is **simulated**: flagged via `human_review_required`
              and printed/logged on the backend — no ticketing integration.
            """
        )

# ---------- Main: send a message ----------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Send a support message")

    if not st.session_state.session_id:
        st.info("Start a new session from the sidebar, or enter an existing Session ID.")

    ticket_id = st.text_input("Ticket ID", value=f"TICKET-{uuid.uuid4().hex[:6].upper()}")
    message = st.text_area("Customer message", height=120, placeholder="Describe the issue...")

    if st.button("🚀 Send", type="primary", disabled=not st.session_state.session_id):
        if not message.strip():
            st.warning("Please enter a message.")
        else:
            with st.spinner("Processing through classification → routing → FAQ → generation → judge..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/api/v1/support/tickets/process",
                        json={
                            "session_id": st.session_state.session_id,
                            "ticket_id": ticket_id,
                            "message": message,
                        },
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        result = resp.json()
                        st.session_state.chat_log.append(
                            {
                                "timestamp": datetime.utcnow().isoformat(),
                                "ticket_id": ticket_id,
                                "customer_message": message,
                                "category": result.get("category"),
                                "urgency": result.get("urgency"),
                                "sentiment": result.get("sentiment"),
                                "selected_faq_ids": result.get("selected_faq_ids"),
                                "assistant_response": result.get("response"),
                                "judge_score": result.get("judge_score"),
                                "retry_count": result.get("retry_count"),
                                "status": result.get("status"),
                                "human_review_required": result.get("human_review_required"),
                            }
                        )
                        st.success("Response received.")
                    else:
                        st.error(f"Backend error {resp.status_code}: {resp.text}")
                except requests.RequestException as exc:
                    st.error(f"Could not reach backend: {exc}")

with col2:
    st.subheader("Latest result")
    if st.session_state.chat_log:
        latest = st.session_state.chat_log[-1]
        st.metric("Category", latest.get("category", "-"))
        st.metric("Urgency", latest.get("urgency", "-"))
        st.metric("Sentiment", latest.get("sentiment", "-"))
        st.metric("Judge Score", latest.get("judge_score", "-"))
        st.metric("Retry Count", latest.get("retry_count", 0))

        faq_ids = latest.get("selected_faq_ids") or []
        st.write("**Selected FAQ IDs:**", ", ".join(faq_ids) if faq_ids else "None")

        if latest.get("human_review_required"):
            st.error("🚨 ESCALATED — Human review required")
        else:
            st.success(f"✅ Status: {latest.get('status')}")
    else:
        st.caption("No messages sent yet.")

st.divider()

# ---------- Conversation history ----------
st.subheader("💬 Conversation History")

if not st.session_state.chat_log:
    st.caption("No conversation yet.")
else:
    for turn in st.session_state.chat_log:
        with st.chat_message("user"):
            st.write(turn.get("customer_message"))
            st.caption(
                f"Ticket: {turn.get('ticket_id')} | "
                f"Category: {turn.get('category')} | "
                f"Urgency: {turn.get('urgency')} | "
                f"Sentiment: {turn.get('sentiment')}"
            )
        with st.chat_message("assistant"):
            st.write(turn.get("assistant_response"))
            faq_ids = turn.get("selected_faq_ids") or []
            meta = (
                f"FAQs: {', '.join(faq_ids) if faq_ids else 'none'} | "
                f"Judge score: {turn.get('judge_score')} | "
                f"Retries: {turn.get('retry_count', 0)} | "
                f"Status: {turn.get('status')}"
            )
            if turn.get("human_review_required"):
                st.warning(f"🚨 Escalated to human review — {meta}")
            else:
                st.caption(meta)
