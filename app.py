"""
Streamlit chat UI. It talks to the FastAPI server over REST (POST /ask),
so the API must be running first.

Terminal 1:  uvicorn main:app
Terminal 2:  streamlit run app.py
"""
import pandas as pd
import requests
import streamlit as st

from config import API_URL

EXAMPLE_QUESTIONS = [
    "What is the minimum attendance required?",
    "What are the subjects in Semester III?",
    "What are the placement eligibility rules?",
]

st.set_page_config(page_title="College Helpdesk", page_icon="🎓")


def call_api(method, path, **kwargs):
    """Call the FastAPI server. Returns (json, error_message)."""
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=180, **kwargs)
    except requests.exceptions.ConnectionError:
        return None, ("Can't reach the API. Start it with `uvicorn main:app` "
                      "in another terminal, then try again.")
    except requests.exceptions.Timeout:
        return None, "The model took too long to reply. Try again, or switch to a smaller model."
    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        return None, str(detail)
    return response.json(), None


if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Try a question")
    for example in EXAMPLE_QUESTIONS:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    with st.expander("Unanswered questions (admin view)"):
        data, error = call_api("GET", "/unanswered")
        if error:
            st.caption(error)
        elif data["count"] == 0:
            st.caption("No unanswered questions yet.")
        else:
            st.dataframe(pd.DataFrame(data["items"])[["timestamp", "question", "reason"]],
                         hide_index=True)

# ---------- Main chat ----------
st.title("College Helpdesk")
st.caption("Ask about the student handbook: attendance, subjects, placement rules and more. "
           "Every answer shows where it came from.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + "; ".join(
                f"{s['source']}, page {s['page']}" for s in msg["sources"]))

typed = st.chat_input("Ask a question about the handbook")
question = typed or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook..."):
            result, error = call_api("POST", "/ask", json={"question": question})
        if error:
            st.error(error)
        else:
            st.markdown(result["answer"])
            if result["sources"]:
                st.caption("Sources: " + "; ".join(
                    f"{s['source']}, page {s['page']}" for s in result["sources"]))
            st.session_state.messages.append({
                "role": "assistant", "content": result["answer"], "sources": result["sources"]})
