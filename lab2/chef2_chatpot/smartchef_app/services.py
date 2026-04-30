import os
import csv
import base64
from unittest import result
from unittest import result
from dotenv import load_dotenv
from pydantic import BaseModel
from tavily import TavilyClient
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import HumanMessage, ToolMessage, RemoveMessage
from langchain.agents.middleware import before_agent
from langchain.agents import AgentState
from langgraph.runtime import Runtime

load_dotenv()

system_prompt = """
You are a Nutrition AI Assistant Agent.
Your job:
- Analyze meals from text or images.
- Estimate calories and nutrition values.
- Search for healthy food places if user asks.
- Store meal data in CSV if requested.

Rules:
- STRICTLY respond in English only.
- Do NOT give medical diagnoses or strict diet plans.
- Always include this disclaimer:
"This is not medical or dietary advice. Consult a qualified professional."
"""
class MealData(BaseModel):
    meal_description: str
    calories: int
    summary: str
    goal: str


def search_healthy_food(query: str, city: str) -> str:
  """Search for healthy restaurants or grocery stores using Tavily."""
  client = TavilyClient()
  full_query = f"healthy food {query} in {city}"
  result = client.search(full_query)
  return str(result)

@tool
def store_meal_data(meal: MealData) -> str:
    """Store meal data in CSV file."""
    file_path = "meals.csv"
    file_exists = os.path.isfile(file_path)
    
    with open(file_path, mode="a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Description", "Calories", "Summary", "Goal"])
        
        writer.writerow([
            meal.meal_description,
            meal.calories,
            meal.summary,
            meal.goal
        ])
    return "Meal data has been saved to your records successfully."

@before_agent
def trim_messages(state: AgentState, runtime: Runtime) -> AgentState:
    """Clean up tool messages to save tokens."""
    trimmed = [
        msg for msg in state["messages"]
        if isinstance(msg, ToolMessage) or msg.content == ""
    ]
    return {"messages": [RemoveMessage(msg.id) for msg in trimmed]}

nutrition_agent = create_agent(
    "gpt-4o-mini", 
    system_prompt=system_prompt,
    tools=[search_healthy_food, store_meal_data],
    checkpointer=InMemorySaver(),
    middleware=[trim_messages]
)