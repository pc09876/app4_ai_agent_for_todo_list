# ================================================================
# 🌟 GEMINI + LANGCHAIN + TODOIST PERSONAL ASSISTANT 🌟
# ------------------------------------------------
# This Python app connects Google Gemini (via LangChain)
# to the Todoist task manager, allowing natural conversation
# for adding and viewing tasks interactively.
# ================================================================

# 🧩 --- IMPORTS ---------------------------------------------------

from dotenv import load_dotenv               # Load environment variables from a .env file
import os                                   # Access OS environment (for API keys)
from todoist_api_python.api import TodoistAPI  # Todoist official Python SDK

# LangChain core message and prompt components
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# LangChain tool system (decorator to expose functions to the agent)
from langchain.tools import tool

# LangChain agent creation helpers
from langchain.agents import create_openai_tools_agent, AgentExecutor

# Google Gemini model wrapper for LangChain
from langchain_google_genai import ChatGoogleGenerativeAI

# Pydantic core import (not required here but kept as per original structure)
from pydantic_core.core_schema import model_field


# 🌍 --- ENVIRONMENT & API INITIALIZATION --------------------------

load_dotenv()  # Load environment variables from the .env file

# Retrieve API keys
todoist_api_key = os.getenv("TODOIST_API_KEY")   # Todoist API key
gemini_api_key = os.getenv("GEMINI_API_KEY")     # Google Gemini API key

# Initialize Todoist client
todoist = TodoistAPI(todoist_api_key)


# 🛠️ --- LANGCHAIN TOOLS -------------------------------------------

@tool
def add_task(task, description=None):
    """
    ➕ Add a new task to the user's Todoist task list.
    Use this when the user wants to add a new task.
    """
    todoist.add_task(content=task, description=description)


@tool
def show_tasks():
    """
    📋 Show all current Todoist tasks.
    Use this tool when the user asks to see their tasks.
    """
    results_paginator = todoist.get_tasks()  # Retrieve user's tasks
    tasks = []

    # Extract each task’s content into a list
    for task_list in results_paginator:
        for task in task_list:
            tasks.append(task.content)

    return tasks  # Return the list of task names to the agent


# 🤖 --- LLM INITIALIZATION ----------------------------------------

tools = [add_task, show_tasks]  # List of app tools available to the LLM

# Initialize Gemini via LangChain interface
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",   # Gemini model (fast + capable)
    google_api_key=gemini_api_key,
    temperature=0.3             # Controls response creativity
)


# 💬 --- PROMPT CONFIGURATION --------------------------------------

system_prompt = """
You are a helpful, intelligent personal assistant connected to Todoist through LangChain and Gemini.

Your role:
- Help the user add new tasks (using the `add_task` tool).
- Help the user view their existing tasks (using the `show_tasks` tool).
- Respond naturally, as if you’re a friendly productivity assistant.

When showing tasks:
- Format them clearly in a bulleted list.
- Include emojis for readability (e.g., 🗒️, 📭, ✅, 🗓️).
- If there are no tasks, reply politely that there are none.
- Never mention tool names or internal functions.
- Keep your tone professional, concise, and supportive.
"""

# Define the message flow structure for LangChain
prompt = ChatPromptTemplate([
    ("system", system_prompt),          # Defines behavior/personality
    MessagesPlaceholder("history"),     # Conversation memory
    ("user", "{input}"),                # Placeholder for new user message
    MessagesPlaceholder("agent_scratchpad")  # Internal reasoning buffer
])


# 🧠 --- AGENT CREATION --------------------------------------------

# Combine the LLM, tools, and prompt into a LangChain agent
agent = create_openai_tools_agent(
    llm,
    tools,
    prompt
)

# Create an executor to run the agent and manage its tool calls
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=False  # Set to True for debugging intermediate steps
)


# 💫 --- MAIN INTERACTIVE LOOP -------------------------------------

history = []  # Keeps track of chat messages (for conversation memory)

while True:
    # 🗣️ Get user input
    user_input = input("You: ")

    # 🚀 Send input + conversation history to the agent for processing
    response = agent_executor.invoke({
        "input": user_input,
        "history": history
    })

    # 💬 Display assistant’s response
    print(response["output"])

    # 🧠 Update conversation history for context retention
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response["output"]))
