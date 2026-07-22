from __future__ import annotations

import re
from typing import Annotated, List, Dict, Optional, TypedDict
from urllib.parse import urljoin
from langchain.agents import create_agent
from langchain_core.tools import tool
from playwright.async_api import async_playwright
# from langchain.agents import create_react_agent
from langchain.messages import ToolMessage
from langchain_openai import ChatOpenAI
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
import logging

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

logging.basicConfig(
    level=logging.INFO
)
basic_model = ChatOpenAI(model="gpt-4.1-mini")
advanced_model = ChatOpenAI(model="gpt-5")
PROMPT = "Eres un asistente de una gran financiera con el proposito de buscar información referente a posibles clientes"
def _clean_text(s: str) -> str:
    # Limpieza simple: colapsar espacios y saltos
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


@tool("browse_url", description="Abre una URL en Chromium (Playwright), espera carga JS, extrae texto principal y (opcional) links. Retorna dict con: final_url, title, text, links[].")
async def browse_url(
    url: str,
    wait_until: str = "networkidle",
    timeout_ms: int = 30_000,
    max_chars: int = 15_000,
    include_links: bool = True,
) -> Dict:
    """
    Abre una URL en Chromium (Playwright), espera carga JS, extrae texto principal y (opcional) links.
    Retorna dict con: final_url, title, text, links[].

    wait_until: "domcontentloaded" | "load" | "networkidle"
    """
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context()
        page = await context.new_page()

        try:
            logging.info("Iniciando la herramienta browser")
            await page.goto(url, wait_until=wait_until, timeout=timeout_ms)

            # Intento extra: a veces hay contenido lazy-load
            await page.wait_for_timeout(800)

            title = await page.title()
            final_url = page.url

            # Extrae texto visible del body (renderizado)
            raw_text = await page.evaluate(
                """() => {
                    // Elimina nodos típicos de ruido antes de extraer texto
                    const selectors = ['nav', 'header', 'footer', 'aside', 'script', 'style', 'noscript'];
                    selectors.forEach(sel => document.querySelectorAll(sel).forEach(n => n.remove()));
                    const body = document.body;
                    return body ? body.innerText : '';
                }"""
            )

            text = _clean_text(raw_text)
            if max_chars and len(text) > max_chars:
                text = text[:max_chars] + "\n\n[TRUNCATED]"

            links: List[str] = []
            if include_links:
                hrefs = await page.evaluate(
                    """() => Array.from(document.querySelectorAll('a[href]'))
                        .map(a => a.getAttribute('href'))
                        .filter(Boolean)"""
                )
                # Normaliza links relativos
                for h in hrefs:
                    if h.startswith("#"):
                        continue
                    links.append(urljoin(final_url, h))

                # Dedup + límite razonable
                seen = set()
                deduped = []
                for l in links:
                    if l not in seen:
                        seen.add(l)
                        deduped.append(l)
                links = deduped[:50]

            return {
                "url": final_url,
                "title": title,
                "text": text,
                "links": links,
            }
        except Exception as e:
            logging.info(f"Error de la herramienta: {e}")
            return {"ok": False, "url": final_url, "error": repr(e)}
        finally:
            await context.close()
            await browser.close()
# # Es mejor usar un modelo de razonamiento cuando se usan tools
# agent = create_agent(
#     model=advanced_model,
#     tools=[browse_url],
#     system_prompt=PROMPT
# )
# ---- LangGraph wiring (esto es lo que te falta) ----

class State(TypedDict):
    messages: Annotated[list, add_messages]

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0).bind_tools([browse_url])
# Nota: usa un modelo que tu wrapper soporte bien con tools.
# Cuando ya funcione, cambias modelo.

tool_node = ToolNode([browse_url])

graph = StateGraph(State)

async def model_node(state: State):
    # Puedes meter system prompt como primer mensaje:
    messages = state["messages"]
    if not messages or messages[0].type != "system":
        from langchain_core.messages import SystemMessage
        messages = [SystemMessage(content=PROMPT)] + messages

    resp = await llm.ainvoke(messages)
    return {"messages": [resp]}

graph.add_node("model", model_node)
graph.add_node("tools", tool_node)

graph.set_entry_point("model")
graph.add_conditional_edges("model", tools_condition)  # decide: tools o END
graph.add_edge("tools", "model")

agent = graph.compile()
