"""
Bedrock AgentCore deep search agent
===================================

This module defines a simple entrypoint for a Strands‑based agent that
leverages Amazon Bedrock AgentCore's managed browser to perform deep
research.  When invoked, the agent is instructed to gather information
from multiple authoritative sources on the Internet using the browser
tool, then synthesize its findings into a comprehensive answer.

The `AgentCoreBrowser` is one of the two built‑in tools exposed by
AgentCore.  According to the official cheat sheet, it allows agents
to access live web content, handle interactive elements (forms,
buttons, etc.), and extract text or structured data from modern
web pages【563440353198238†L774-L798】.  The browser manages session
state, cookies and dynamic content, enabling multi‑step workflows such
as searching, navigating through results and extracting content【563440353198238†L818-L831】.

To encourage thorough research, this agent sets a custom system
prompt.  It tells the underlying model to initiate a browser session,
run multiple searches when necessary, open the top relevant pages,
extract key information and continue until it has enough material to
produce a well‑rounded response.  This behaviour aligns with the
concept of “DeepSearch,” which emphasises breadth and depth of
coverage rather than returning a single superficial result【671885200817345†L60-L75】.

You can deploy this module to Bedrock AgentCore by running
`agentcore configure --entrypoint bedrock_deep_search_agent.py` and
`agentcore launch`.  Be sure to grant the runtime IAM role
permissions such as `bedrock-agentcore:StartBrowserSession` and
related actions so the agent can start and control browser sessions
【291657240366257†L164-L260】.
"""

from __future__ import annotations

import os
from typing import Any, Dict

from bedrock_agentcore import BedrockAgentCoreApp
from strands import Agent

try:
    # `AgentCoreBrowser` provides the managed browser capability.  It
    # resides in the `strands_tools.browser` package.  When imported,
    # it exposes a `.browser` attribute that can be attached to a
    # Strands agent as a tool.
    from strands_tools.browser import AgentCoreBrowser
except ImportError as err:
    # If the browser tool is not available, fail fast with a clear
    # error message.  This makes it obvious during deployment what
    # package needs to be installed (e.g., `strands-tools`).
    raise ImportError(
        "Failed to import AgentCoreBrowser. Ensure that the 'strands-tools'"
        " package is installed and available in your environment."
    ) from err


def create_agent() -> Agent:
    """Constructs and returns a Strands agent configured for deep research.

    The agent uses a Bedrock foundation model and attaches the
    AgentCore Browser as a tool.  A custom system prompt instructs
    the model to perform deep search: initialise a browser session,
    conduct one or more search queries, open the most relevant links,
    extract important details and compile a comprehensive answer.

    Returns
    -------
    Agent
        The configured Strands agent.
    """
    # Determine the AWS region for the browser tool.  If the
    # AWS_REGION environment variable is set (as it typically is in
    # AgentCore deployments), use it; otherwise default to us-east-1.
    region = os.environ.get("AWS_REGION", "us-east-1")

    # Instantiate the browser tool.  This tool will spin up a secure
    # browser session on demand and allow the agent to navigate,
    # interact and extract information from websites【563440353198238†L774-L798】.
    agent_core_browser = AgentCoreBrowser(region=region)

    # Choose a Bedrock model.  Here we reuse the same model ID from
    # the sample template.  You can substitute other supported
    # Bedrock LLMs (e.g., Claude Sonnet, Claude Opus, etc.) provided
    # your account has access to them.
    model_id = "global.anthropic.claude-haiku-4-5-20251001-v1:0"

    # Define the system prompt to guide the agent’s behaviour.  It
    # describes the DeepSearch workflow and instructs the model to use
    # the browser tool effectively.  Feel free to adjust this prompt
    # based on your needs (e.g., add limits on the number of pages or
    # specify preferred sources).
    system_prompt = (
        "You are a DeepSearch research assistant. When given a query, "
        "conduct thorough research using the Browser tool. Begin by "
        "starting a browser session, then perform one or more searches "
        "to discover relevant sources. Visit the top authoritative pages, "
        "extract key facts, statistics and insights, and compile them into "
        "a comprehensive, well‑structured answer. Cite the sources you used."
    )

    # Create the agent with the browser tool attached.  Passing a list of
    # tools allows the LLM to decide when to invoke the browser during
    # reasoning【563440353198238†L818-L831】.
    agent = Agent(
        model=model_id,
        tools=[agent_core_browser.browser],
        system_prompt=system_prompt,
    )
    return agent


# Instantiate the Bedrock AgentCore application.  This object wraps
# your agent function and exposes it as an HTTP endpoint when run
# under AgentCore Runtime.
app = BedrockAgentCoreApp()


@app.entrypoint
def invoke(payload: Dict[str, Any], context: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Handle incoming invocation requests.

    Parameters
    ----------
    payload : dict
        The JSON payload provided by AgentCore.  It should include a
        `prompt` key containing the user's message.  If absent, a
        default greeting is used.
    context : dict, optional
        Additional context provided by AgentCore (unused).

    Returns
    -------
    dict
        A JSON object containing the agent's response under the
        `result` key.  If an error occurs during processing, an
        `error` key will be returned instead.
    """
    try:
        # Extract the user message from the payload.  Provide a
        # sensible default if none is supplied.
        user_message = payload.get("prompt", "Hello! How can I help you today?")

        # Create a new agent instance for each invocation.  This
        # ensures a fresh browser session and avoids shared state
        # across requests.  If you wish to reuse an agent across
        # invocations (e.g., to maintain memory), you can move
        # `create_agent()` outside this function and reuse the
        # instance; however, be aware that browser sessions may need
        # resetting.
        agent = create_agent()

        # Send the user's message to the agent.  The agent will
        # decide whether to call the Browser tool based on the
        # system prompt and the query.
        result = agent(user_message)

        # Return the message from the agent as the result.
        return {"result": result.message}
    except Exception as exc:
        # Catch and return any errors to prevent the runtime from
        # failing silently.
        return {"error": f"Error: {str(exc)}"}


if __name__ == "__main__":
    # When run locally, start the Flask server provided by
    # BedrockAgentCoreApp.  This allows local testing via curl or a
    # browser at http://localhost:8080/invocations.
    app.run()