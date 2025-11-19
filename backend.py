from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from typing import TypedDict, Annotated
from dotenv import load_dotenv

load_dotenv()

model_id = "google/gemma-3-270m-it"

local_llm = HuggingFacePipeline.from_model_id(
    model_id=model_id,
    task='text-generation'
)

llm = ChatHuggingFace(
    llm=local_llm
)

print("Model loaded successfully!")

class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):

    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}

checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

# initial_state = {
#     "messages": [
#         SystemMessage(content="You are a helpful assistant."),
#         HumanMessage(content="Hello! What's the weather like today?")
#     ]
# }

# result_state = chatbot.invoke(initial_state)
# model_response = result_state['messages'][-1].content.split('<start_of_turn>model')[-1]

# print("Model response:", model_response)