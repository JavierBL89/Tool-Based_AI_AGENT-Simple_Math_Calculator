from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent
from langchain_core.tools import tool
import re
import os
from langchain_core.messages import HumanMessage, SystemMessage
from calculator import add_numbers, add_numbers_from_text, add_numbers_with_complex_output, subtract_numbers,multiply_numbers, divide_numbers


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


agent_1= initialize_agent(
    tools=[add_numbers, subtract_numbers], ## available tools
    llm=llm, 
    agent="zero-shot-react-description",
    verbose=True,
    handle_parsing_errors=True)

agent_2 = initialize_agent(
    tools= [add_numbers_from_text],
    llm=llm,
    agent="structured-chat-zero-shot-react-description",
    verbose=True
)

## BEST AGENT TYPE FOR HANDLING STRUCTURED OUTPUT PARSINGS
agent_3 = initialize_agent(
    tools= [add_numbers_with_complex_output, subtract_numbers, multiply_numbers,divide_numbers],
    llm=llm,
    agent="openai-functions",
    verbose=True
)
#query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total?"
#query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total when substracting the numbers?"
#query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total when multiplying the numbers?"
query = "In 2023, the US GDP was approximately $27.72 trillion, Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion. What is the total when dividing the numbers?"
response = agent_3.invoke({"input": query})
#response =agent.run("In 2023, the US GDP was approximately $27.72 trillion, while Canada's was around $2.14 trillion and Mexico's was about $1.79 trillion what is the total.")

print(response["output"])
if __name__ == "__main__":

    print("App running...")

