import os
import csv
import base64

from dotenv import load_dotenv
from pydantic import BaseModel
from tavily import TavilyClient
from langchain.tools import tool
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
- Analyze meals from text or images
- Estimate calories and nutrition values
- Give simple and safe recommendations
- Search for healthy food places if user asks
- Store structured meal data in CSV if requested

Rules:
- Do NOT give medical diagnoses
- Do NOT create strict diet plans
- Always include this disclaimer:
"This is not medical or dietary advice. Consult a qualified professional."

Use tools only when needed and ask for missing info before storing.
"""


class MealData(BaseModel):
    meal_description: str
    calories: int
    summary: str
    goal: str


@tool
def search_healthy_food(query: str, city: str) -> str:
    """Search for healthy restaurants or grocery stores (simple wrapper)."""
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    full_query = f"healthy food {query} in {city}"
    result = client.search(full_query)
    return str(result)


@tool
def store_meal_data(meal: MealData) -> str:
    """Append meal data to a CSV file (simple format)."""
    file_path = "meals.csv"
    file_exists = os.path.isfile(file_path)
    with open(file_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Description", "Calories", "Summary", "Goal"])
        writer.writerow([meal.meal_description, meal.calories, meal.summary, meal.goal])
    return "Meal stored successfully"


@before_agent
def trim_messages(state: AgentState, runtime: Runtime) -> AgentState:
    """Simple trimming: remove tool messages and empty messages."""
    msgs = state.get("messages", [])
    trimmed = [m for m in msgs if isinstance(m, ToolMessage) or getattr(m, "content", "") == ""]
    return {"messages": [RemoveMessage(m.id) for m in trimmed]}


nutrition_agent = create_agent(
    "gpt-4o-mini",
    system_prompt=system_prompt,
    tools=[search_healthy_food, store_meal_data],
    checkpointer=InMemorySaver(),
    middleware=[trim_messages]
)


def encode_image_to_base64(path: str) -> str:
    with open(path, "rb") as img:
        return base64.b64encode(img.read()).decode("utf-8")


def invoke_agent(message, thread_id: int = 1):
    """Call agent with either text or multimodal content (list of blocks)."""
    return nutrition_agent.invoke({"messages": [HumanMessage(content=message)]}, config={"configurable": {"thread_id": thread_id}})


def analyze_meal(description: str, image_path: str = None, thread_id: int = 1):
    if image_path:
        b64 = encode_image_to_base64(image_path)
        content = [
            {"type": "text", "text": description},
            {"type": "image", "base64": b64, "mime_type": "image/jpeg"}
        ]
    else:
        content = description
    return invoke_agent(content, thread_id)


def search_healthy_options(query: str, city: str, thread_id: int = 1):
    return invoke_agent(f"Find healthy {query} in {city}", thread_id)


def save_meal(description: str, calories: int, summary: str, goal: str, thread_id: int = 1):
    meal = MealData(
        meal_description=description,
        calories=calories,
        summary=summary,
        goal=goal
    )
    return store_meal_data(meal)