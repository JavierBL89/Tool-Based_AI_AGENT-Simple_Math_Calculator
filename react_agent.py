from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent
from langchain_core.tools import tool
import re
import os
from langgraph.prebuilt import create_react_agent
from calculator import add_numbers, add_numbers_from_text, add_numbers_with_complex_output, subtract_numbers,multiply_numbers, divide_numbers,calculate_power


"""
create_react_agent creates a graph with these key nodes:

Agent Node: Calls the LLM with the message history
Tools Node: Executes any tool calls from the LLM's response
Continue/End Nodes: Manage the workflow based on whether tool calls are present

The graph follows this process:

User message enters the graph
LLM generates a response, potentially with tool calls
If tool calls exist, they're executed and their results are added to the message history
The updated messages are sent back to the LLM
This loop continues until the LLM responds without tool calls
The final state with all messages is returned

"""


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

## BEST AGENT Use create_react_agent (LangGraph) when you want: speed + reliability fewer parsing failures

agent_1= create_react_agent(model=llm, tools= [add_numbers_with_complex_output, subtract_numbers, multiply_numbers,divide_numbers, calculate_power],
    # Optional: Add a system message to guide the agent's behavior
    prompt="You are a helpful mathematical assistant that can perform various operations. Use the tools precisely and explain your reasoning clearly."
)


#query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total?"
#query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total when substracting the numbers?"
#query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total when multiplying the numbers?"
#query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total when dividing the numbers?"
query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total when calculating the total sum with the power of the first number?"

query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total?"
msgs = agent_1.invoke({"messages": [("human", query)]})

#response =agent.run("In 2023, the US GDP was approximately $27.72 trillion, while Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion what is the total.")

print(msgs["messages"][-1].content)

if __name__ == "__main__":

    print("App running...")

