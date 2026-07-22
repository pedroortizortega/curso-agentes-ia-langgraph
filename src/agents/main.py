from cmd import PROMPT
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse


basic_model = ChatOpenAI(model="gpt-4.1-mini")
advanced_model = ChatOpenAI(model="gpt-4.1")
PROMPT = "Eres un asistente de una gran financiera con el proposito de buscar información referente a posibles clientes"

# @wrap_model_call
# def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
#     """Choose model based on conversation complexity."""
#     message_count = len(request.state["messages"])

#     if message_count > 10:
#         # Use an advanced model for longer conversations
#         model = advanced_model
#     else:
#         model = basic_model

#     return handler(request.override(model=model))


@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Results for: {query}"

@tool
def get_weather(location: str) -> str:
    """Get weather information for a location."""
    return f"Weather in {location}: Sunny, 72°F"



# @wrap_tool_call
# def handle_tool_errors(request, handler):
#     """Handle tool execution errors with custom messages."""
#     try:
#         return handler(request)
#     except Exception as e:
#         # Return a custom error message to the model
#         return ToolMessage(
#             content=f"Tool error: Please check your input and try again. ({str(e)})",
#             tool_call_id=request.tool_call["id"]
#         )

agent = create_agent(
    model=basic_model,
    tools=[search, get_weather],
    # middleware=[dynamic_model_selection],
    system_prompt=PROMPT
)

# def main():
#     pass


# if __name__ == "__main__":
#     agent.invoke(
#         {
#             "messages": [
#                 {
#                     "role": "user",
#                     "content": "Puedes buscar inforamcion de la empresa CONSORCIO CONSTRUCTOR ECO DEL BAJIO S.A. DE C.V. y darme un perfil financiero completo de la empresa"
#                 }
#             ]
#         }
#     )
#####################################