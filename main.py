from dotenv import load_dotenv
import os
from todoist_api_python.api import TodoistAPI

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic_core.core_schema import model_field
from langchain.tools import tool
from langchain.agents import create_openai_tools_agent, AgentExecutor

load_dotenv()

todoist_api_key = os.getenv("TODOIST_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")

# Initialization of the Todoist API Key
todoist = TodoistAPI(todoist_api_key)

# Activate a Langchain Tool for this function
@tool
def add_task(task, description=None):
    """
    Add a new task to the user's task list.
    Use this when the user wants to add a new task.
    """
    todoist.add_task(content=task,
                     description=description)

@tool
def show_tasks():
    """show all tasks for Todoist, Use this tool when the user wants to see his tasks."""
    results_paginator = todoist.get_tasks() # breaks down the tasks into tokens
    tasks = []
    # Extracting the tasks from the paginator
    for task_list in results_paginator:
        # Extracting each task's content into a list
        for task in task_list:
            tasks.append(task.content)
    return tasks



# LLM Initialization
tools = [add_task, show_tasks]  # A list of all the app's functions, operating with Langchain Tools.
llm = ChatGoogleGenerativeAI(
        model = "gemini-2.5-flash",  # The LLM model of Gemini to use
        google_api_key = gemini_api_key,
        temperature = 0.3  # The extent of creativity of the model
)

# Creating The Prompts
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

# receives a list of two tuples and also placeholders
prompt = ChatPromptTemplate([
    ("system", system_prompt),
    MessagesPlaceholder("history"), # the history is sent to this prompt memory
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad")
])
# The Prompt transfers the info to the LLM and then to the output parser
#chain = prompt | llm | StrOutputParser()
agent = create_openai_tools_agent(llm, tools, prompt) # keep this order of arguments
agent_executor = AgentExecutor(agent = agent, tools = tools,
                               verbose = False)
# verbose: shows intermediate results/thinking of the agent.

#response = chain.invoke({"input": user_input})

history = []
while True:
    user_input = input("You: ")
    response = agent_executor.invoke({"input": user_input,
                                      "history": history}) # Generates the response
    print(response["output"])
    history.append(HumanMessage(content=user_input)) # memory of the user prompt
    history.append(AIMessage(content=response["output"])) # memory of the AI response


