# Import environment variable loader (for API keys in .env)
from dotenv import load_dotenv
import os
import re

# Import the official Todoist API Python client
from todoist_api_python.api import TodoistAPI

# Import core message types used by LangChain for chat history
from langchain_core.messages import HumanMessage, AIMessage

# Import prompt templates and placeholders for structured prompting
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Import LangChain’s tool decorator (used to register functions as tools)
from langchain_core.tools import tool

# Import helpers for creating a tool-using agent
from langchain.agents import create_openai_tools_agent, AgentExecutor

# Import Gemini model wrapper for LangChain
from langchain_google_genai import ChatGoogleGenerativeAI


# ---------------------------------------------------------
# 1️⃣  Load environment variables (API keys)
# ---------------------------------------------------------
# Load environment variables from .env file (should contain API keys)
load_dotenv()

# Retrieve API keys from environment variables
# TODOIST_API_KEY: Your Todoist API key from https://todoist.com/prefs/integrations
# GEMINI_API_KEY: Your Google Gemini API key from Google AI Studio
todoist_api_key = os.getenv("TODOIST_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")

# Validate that API keys are present
if not todoist_api_key or not gemini_api_key:
    raise ValueError("Missing required API keys. Please check your .env file.")

# ---------------------------------------------------------
# 2️⃣  Initialize Todoist API client
# ---------------------------------------------------------
# The Todoist API class handles authentication and API calls to the user's Todoist account.
todoist = TodoistAPI(todoist_api_key)


# ---------------------------------------------------------
# 3️⃣  Define LangChain Tools
# ---------------------------------------------------------
# Tools are functions that the AI agent can call to perform real actions (like adding or showing tasks).
# Each @tool-decorated function will be available to the LLM as a callable operation.

@tool
def add_task(task, description=None):
    """
    Add a new task to the user's Todoist task list.

    Parameters:
        task: The main content/title of the task (required)
        description: Optional additional details about the task

    Returns:
        A confirmation message

    Use this when the user wants to:
    - Create a new task
    - Add something to their to-do list
    - Remember to do something
    """
    # Call the Todoist API to add the task
    new_task = todoist.add_task(content=task, description=description)
    # Return a confirmation message so the LLM can respond meaningfully
    return f"Task '{new_task.content}' added successfully."


@tool
def show_tasks():
    """
    Retrieve and display all current Todoist tasks in a readable, filtered format.
    Filters out Todoist's default marketing/onboarding tasks.
    """
    try:
        results_paginator = todoist.get_tasks()
        tasks = []

        # Iterate through paginated task results
        for page in results_paginator:
            for task in page:
                tasks.append(task)

        if not tasks:
            return "📭 You have no active tasks right now."

        # Keywords or patterns to filter out (marketing or onboarding)
        filter_patterns = [
            r"watch", r"youtube", r"todoist\.com", r"help/articles",
            r"getting started", r"organize with projects",
            r"capture", r"clarify", r"complete", r"discover layouts",
            r"receive monthly todoist inspiration", r"youtu"
        ]

        # Compile regex pattern
        combined_pattern = re.compile("|".join(filter_patterns), re.IGNORECASE)

        # Filter out unwanted tasks
        user_tasks = [t for t in tasks if not combined_pattern.search(t.content)]

        if not user_tasks:
            return "📭 You have no personal tasks right now (only Todoist tutorials were found)."

        # Format real user tasks
        formatted_tasks = []
        for t in user_tasks:
            due_text = f" (🗓️ {t.due.date})" if t.due else ""
            formatted_tasks.append(f"• {t.content}{due_text}")

        return "🗒️ Here’s your current personal Todoist task list:\n\n" + "\n".join(formatted_tasks)

    except Exception as e:
        print("DEBUG ERROR:", str(e))
        return f"⚠️ I encountered an issue retrieving your tasks: {str(e)}"

# Gather all Langchain's defined tools into a list for the agent
tools = [add_task, show_tasks]


# ---------------------------------------------------------
# 4️⃣  Initialize the LLM (Gemini model)
# ---------------------------------------------------------
# LangChain integrates with Google Gemini LLM through this wrapper.
# You can control model type, API key, and creativity (temperature).
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",      # Gemini model to use (fast + capable)
    google_api_key=gemini_api_key, # Gemini API key for authentication
    temperature=0.3                # Lower = more focused and deterministic
)

# ---------------------------------------------------------
# 5️⃣  Define the system prompt
# ---------------------------------------------------------
# The system prompt gives the AI its role, purpose, and behavioral instructions.
# It defines the “personality” and how it should use tools.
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
- Never repeat tool names or internal function details — only give the user the final, formatted response.

Keep your tone professional, concise, and supportive.
"""

# ---------------------------------------------------------
# 6️⃣  Create a structured chat prompt template
# ---------------------------------------------------------
# ChatPromptTemplate defines how user input, system instructions, and chat history
# are combined before being sent to the model.
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),           # Base role and behavior definition
    MessagesPlaceholder("history"),      # Past messages between user and AI
    ("user", "{input}"),                 # Placeholder for the new user message
    MessagesPlaceholder("agent_scratchpad")  # Internal reasoning trace for tool use
])

# ---------------------------------------------------------
# 7️⃣  Create the LangChain Agent
# ---------------------------------------------------------
# The agent combines the LLM, tools, and prompt template
# so it can reason about when to call which tool.
agent = create_openai_tools_agent(llm, tools, prompt)

# AgentExecutor manages the actual execution of the agent’s reasoning and tool calls.
# `verbose=False` hides intermediate reasoning steps of the agent.
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

# ---------------------------------------------------------
# 8️⃣  Main interaction loop
# ---------------------------------------------------------
# This is the user-facing console interface that continuously accepts input
# and displays the AI’s response.
history = []  # Keeps a running record of past messages for conversational memory.

print("✅ Todoist Assistant is running. Type 'exit' to quit.\n")

while True:
    # Wait for user input
    user_input = input("You: ")

    # Allow user to exit the conversation
    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye 👋")
        break

    # Pass user input and conversation history to the agent
    response = agent_executor.invoke({
        "input": user_input,
        "history": history
    })

    # Display the agent's response
    print("AI:", response["output"])

    # Update conversation history for context in future interactions
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response["output"]))
