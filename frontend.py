import streamlit as st
from backend import chatbot
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(
    page_title="Local LLM Chatbot",
    layout="centered"
)

st.title("Local LLM Chatbot")
st.markdown("Chat with a locally running large language model.")

CONFIG = {'configurable': {'thread_id': 'thread-1'}}

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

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