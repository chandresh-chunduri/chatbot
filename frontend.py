import streamlit as st
from backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage
import uuid

def generate_thread_id():
    return str(uuid.uuid4())

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    try:
        state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
        messages = state.values.get('messages', [])
        
        temp_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = 'user'
            elif isinstance(msg, AIMessage):
                role = 'assistant'
            else:
                continue
            temp_messages.append({'role': role, 'content': msg.content})
        
        return temp_messages
    except Exception as e:
        st.error(f"Error loading conversation: {e}")
        return []

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

add_thread(st.session_state['thread_id'])

CONFIG = {
    "configurable": {"thread_id": st.session_state["thread_id"]},
    "metadata": {
        "thread_id": st.session_state["thread_id"]
    },
    "run_name": "chat_turn",
}
st.sidebar.title('Local LLM Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        st.session_state['message_history'] = load_conversation(thread_id)

st.set_page_config(
    page_title="Local LLM Chatbot",
    layout="wide",
    initial_sidebar_state="expanded" 
)

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type your message here...')

if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    with st.chat_message('assistant'):
        try:
            full_response = [""]
            message_placeholder = st.empty()
            
            def stream_generator():
                for message_chunk, metadata in chatbot.stream(
                    {'messages': [HumanMessage(content=user_input)]},
                    config=CONFIG,
                    stream_mode='messages'
                ):
                    if isinstance(message_chunk, AIMessage):
                        content = message_chunk.content
                        if content:
                            full_response[0] += content
                            yield content
            
            for chunk in stream_generator():
                message_placeholder.markdown(full_response[0])
            
            message_placeholder.markdown(full_response[0])
            st.session_state['message_history'].append({
                'role': 'assistant', 
                'content': full_response[0]
            })
        except Exception as e:
            error_message = f"Error: {str(e)}"
            st.error(error_message)
            st.session_state['message_history'].append({
                'role': 'assistant', 
                'content': error_message
            })