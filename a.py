# Chat Model Documents: https://python.langchain.com/v0.2/docs/integrations/chat/
# Google GenAI Chat Model: https://python.langchain.com/docs/integrations/chat/google_generative_ai/

from typing import TypedDict, List
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI

load_dotenv()

class AgentState(TypedDict):
    messages : List[HumanMessage]


#llm = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")
model = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

def process(state: AgentState) -> AgentState:
    response = model.invoke(state["messages"])
    print(f"\nAI: {response.content}")
    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END) 
agent = graph.compile()

user_input = input("Enter: ")
while user_input != "exit":
    agent.invoke({"messages": [HumanMessage(content=user_input)]})
    user_input = input("Enter: ")