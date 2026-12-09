"""Streamlit chat UI for the Vectra IT helpdesk assistant (a demo front end for the API).

    uv run --group ui streamlit run ui/app.py

Needs the API running (UI_API_URL, default http://127.0.0.1:8000) and API_KEY in .env.
Answers stream in as they are generated; the validated final answer always replaces the
streamed text, and the cited articles are shown under it.
"""

import httpx
import streamlit as st
from api_client import ApiError, Delta, Final, UISettings, is_ready, stream_answer

st.set_page_config(page_title="Vectra IT Helpdesk", page_icon="💬")


@st.cache_resource
def _settings() -> UISettings:
    return UISettings()


@st.cache_resource
def _client(base_url: str) -> httpx.Client:
    return httpx.Client(base_url=base_url, timeout=60)


def _render(message: dict) -> None:
    st.markdown(message["text"])
    if message.get("citations"):
        st.caption("Sources: " + ", ".join(message["citations"]))
    elif message.get("abstained"):
        st.caption("Not covered by the IT knowledge base")


settings = _settings()
client = _client(settings.ui_api_url)

with st.sidebar:
    st.header("Vectra IT Helpdesk")
    st.write("Answers come only from the approved IT knowledge base, with the articles they rely on.")
    st.write("Please do not share passwords or one-time codes.")
    if is_ready(client):
        st.success("Assistant online")
    else:
        st.error("Assistant offline")
    if st.button("New conversation"):
        st.session_state.messages = []

st.title("IT Helpdesk Assistant")
if settings.api_key is None:
    st.error("API_KEY is not configured for the UI.")
    st.stop()

messages: list[dict] = st.session_state.setdefault("messages", [])
for message in messages:
    with st.chat_message(message["role"]):
        _render(message)

if question := st.chat_input("Ask an IT question, e.g. 'ZenTunnel shows error ZT-401'"):
    messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        shown = ""
        reply: dict
        try:
            for event in stream_answer(client, settings.api_key.get_secret_value(), question):
                if isinstance(event, Delta):
                    shown += event.text
                    placeholder.markdown(shown + "▌")
                elif isinstance(event, Final):
                    # The validated answer is authoritative: it replaces whatever was streamed.
                    reply = {"role": "assistant", "text": event.answer,
                             "citations": event.citations, "abstained": event.abstained}
            placeholder.empty()
            _render(reply)
        except ApiError as error:
            reply = {"role": "assistant", "text": error.message}
            placeholder.warning(error.message)
        except httpx.HTTPError:
            reply = {"role": "assistant", "text": "The assistant cannot be reached right now. Please raise a ticket."}
            placeholder.error(reply["text"])
    messages.append(reply)
