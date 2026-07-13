from langgraph.graph import START, END, StateGraph 
from langgraph.graph.message import add_messages 
from typing import TypedDict, Annotated, List, Optional
from langchain_core.messages import BaseMessage, HumanMessage 
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI  
from langgraph.checkpoint.memory import InMemorySaver  
from langchain_community.tools import DuckDuckGoSearchRun  
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.tools import tool 
from dotenv import load_dotenv 

load_dotenv()

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash-lite') 

search_tool = DuckDuckGoSearchRun() 

@tool() 
def save_search(file_path: str, text: str):  
    """This is a tool usage for saving text in markdown file""" 
    with open(file_path, 'w')  as f: 
        f.write(text) 
    
    return {'status': "success on saving text in markdown file"} 

tools = [search_tool, save_search] 


llm_with_tools = llm.bind_tools(tools)    
tool_node = ToolNode(tools)


class Messages(TypedDict): 
    messages: Annotated[List[BaseMessage], add_messages]   
    status: Optional[str]

checkpointer = InMemorySaver()  

def chat_node(state: Messages): 
    messages = state['messages'] 

    response = llm_with_tools.invoke(messages)  

    return {'messages': [response]} 

graph = StateGraph(Messages) 

graph.add_node('chat_node', chat_node)  
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node') 
graph.add_conditional_edges('chat_node', tools_condition) 
graph.add_edge('tools', 'chat_node') 

workflow = graph.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": '1'}} 
while True: 
    user_input = input("User: ")  

    if user_input.lower() == 'exit' or user_input.lower() =='bye':   
        print('AI: See you later')
        break
    
    ai_response = workflow.invoke({"messages": [HumanMessage(user_input)]}, config)  

    
    print("AI: ", ai_response['messages'][-1].content, "\n")