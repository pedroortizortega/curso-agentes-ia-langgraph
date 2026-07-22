from cmd import PROMPT
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse


basic_model = ChatOpenAI(model="gpt-4.1-mini")
advanced_model = ChatOpenAI(model="gpt-5")
PROMPT = "Eres un asistente de una gran financiera con el proposito de buscar información referente a posibles clientes"


##########
# tools
@tool("print_query", description="Print the query.")
def print_query(query: str) -> str:
    """Print the query."""
    return f"Query: {query}"

@tool("get_weather", description="Get weather information for a location")
def get_weather(location: str) -> str:
    """Get weather information for a location."""
    return f"Weather in {location}: Sunny, 72°F"
###########

# Es mejor usar un modelo de razonamiento cuando se usan tools
agent = create_agent(
    model=advanced_model,
    tools=[search, get_weather],
    system_prompt=PROMPT
)

