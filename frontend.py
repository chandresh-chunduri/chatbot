import streamlit as st
from backend import chatbot
from langchain_core.messages import HumanMessage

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
        with st.spinner('Thinking...'):
            response = chatbot.invoke(
                {'messages': [HumanMessage(content=user_input)]}, 
                config=CONFIG
            )
            ai_message = response['messages'][-1].content.split('<start_of_turn>model')[-1]
            st.text(ai_message)
    
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})