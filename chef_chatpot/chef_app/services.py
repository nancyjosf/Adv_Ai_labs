import os
import base64
from typing import List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from pydantic import BaseModel

load_dotenv()

class Ingredient(BaseModel):
    name: str
    status: str

class Meal(BaseModel):
    meal_name: str
    cooking_time: str
    number_of_individuals: str
    ingredients: List[Ingredient]
    instructions: List[str]

class ChefResponse(BaseModel):
    meals: List[Meal]


def chef_response(ingredients_text=None, image_file=None):
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
    
    content_list = []
    
    if ingredients_text:
        content_list.append({
            "type": "text", 
            "text": f"Suggested meals for these ingredients: {ingredients_text}"
        })
    
    if image_file:
        image_data = base64.b64encode(image_file.read()).decode("utf-8")
        mime_type = getattr(image_file, "content_type", None) or "image/jpeg"
        content_list.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{image_data}"}
        })

    if not content_list:
        return None
   
    system_prompt = """You are a chef assistant. You will be given a list of ingredients and/or an image of food. Your task is to suggest meals that can be made with those ingredients or identify the meal in the image. For each suggested meal, provide the meal name, cooking time, number of individuals it serves, a list of ingredients with their status (available or missing), and step-by-step cooking instructions.
    Respond in the following JSON format:"""

    chef_agent = create_agent(
        llm, 
        system_prompt=system_prompt, 
        response_format=ChefResponse
    )
    
    result = chef_agent.invoke({"messages": [HumanMessage(content=content_list)]})
    
    return result.get('structured_response')