import streamlit as st
from openai import OpenAI
from openai.types.chat import ChatCompletionUserMessageParam


def inject_chat_css():
    """Inject custom CSS for fixed chat input and scrollable history."""
    st.markdown(
        """
        <style>
        .stChatInput {
            position: fixed;
            bottom: 0;
            left: 0;
            right: 0;
            padding: 1rem;
            background-color: white;
            z-index: 1000;
            box-shadow: 0 -2px 5px rgba(0,0,0,0.1);
        }
        .main .block-container {
            padding-bottom: 8rem;
        }
        .main {
            overflow-y: auto;
        }
        .stTabs {
            z-index: 1000;
            position: relative;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def display_chat_messages(messages):
    """Display previous chat messages in Streamlit chat UI."""
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])


def send_prompt_to_llm(client, messages, model):
    """Send messages to OpenAI LLM and return streamed response."""

    prepared_messages = [
        ChatCompletionUserMessageParam(role=msg["role"], content=msg["content"])
        for msg in messages
    ]

    stream = client.chat.completions.create(
        model=model,
        messages=prepared_messages,
        stream=True,
    )
    # st.write_stream is specific to your version of Streamlit
    response_text = st.write_stream(stream)
    return response_text


def handle_user_input(prompt, client, messages, model):
    """Update session state with user input and assistant response."""
    st.session_state.processing = True
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response_text = send_prompt_to_llm(client, st.session_state.messages, model)

    st.session_state.messages.append({"role": "assistant", "content": response_text})
    st.session_state.processing = False

def render_chat_tab():
    """Render the SDK LLM chat interface."""
    st.warning("⚠️ You can send a maximum of 3 requests per minute.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "openai_model" not in st.session_state:
        st.session_state.openai_model = "gpt-4.1-nano"
    if "processing" not in st.session_state:
        st.session_state.processing = False

    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    display_chat_messages(st.session_state.messages)

    prompt = st.chat_input("Type your message", disabled=st.session_state.processing)

    if prompt:
        handle_user_input(prompt, client, st.session_state.messages, st.session_state.openai_model)
        st.rerun()

