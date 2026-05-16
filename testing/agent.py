from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated, Any

import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import dotenv_values
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


config = dotenv_values(".env")

UGANDA_WEATHER_URL = "https://www.mwe.go.ug/weather"
TOMATO_DISEASE_GUIDE = "https://hgic.clemson.edu/factsheet/tomato-diseases-disorders/"


@st.cache_resource
def get_llm():
    return ChatGroq(
        api_key=config["GROQ_API_KEY"],
        model=config["GROQ_API_MODEL"],
        temperature=0.1,
        max_tokens=2048,
    )


def fetch_page_text(url: str, max_chars: int = 6000) -> str:
    response = requests.get(
        url,
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    return " ".join(soup.stripped_strings)[:max_chars]


def _json_from_text(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("The LLM response did not contain a JSON object.")
    return json.loads(text[start : end + 1])


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    thread_id: str
    source_url: str
    source_text: str


def general_answer_node(state: State):
    llm = get_llm()
    user_query = state["messages"][-1].content

    system_prompt = SystemMessage(
        content=(
            "You are a practical smart farming assistant for Ugandan vegetable farmers. "
            "The supported crops are tomato, green pepper, sukuma wiki, and broccoli. "
            "Answer in farmer-friendly language. Do not generate programming code. "
            "When the farmer asks about irrigation, explain the idea but do not claim "
            "that you directly operated hardware unless the control engine did it."
        )
    )

    response: AIMessage = llm.invoke([system_prompt, HumanMessage(content=user_query)])
    return {"messages": [response]}


graph_builder = StateGraph(State)
graph_builder.add_node("general_answer", general_answer_node)
graph_builder.add_edge(START, "general_answer")
graph_builder.add_edge("general_answer", END)
compiled_graph = graph_builder.compile()


def ask_crop_agent(user_query: str, thread_id: str = "crop-agent"):
    state: State = {
        "messages": [HumanMessage(content=user_query)],
        "thread_id": thread_id,
        "source_url": "",
        "source_text": "",
    }
    result = compiled_graph.invoke(
        state,
        config={"configurable": {"thread_id": thread_id}},
    )
    return result["messages"][-1].content


def analyze_weather_for_irrigation(
    crop: str,
    sensor_data: dict[str, Any],
    weather_url: str = UGANDA_WEATHER_URL,
) -> dict[str, Any]:
    """Return a structured weather decision for the autonomous controller.

    This is intended to be called by app.py only every six hours. The LLM does
    not directly send serial commands; app.py validates and sends allowed actions.
    """

    source_text = fetch_page_text(weather_url)
    llm = get_llm()

    system_prompt = SystemMessage(
        content=(
            "You are the weather decision layer of an autonomous smart irrigation system. "
            "Use the provided weather source and sensor readings to decide whether irrigation "
            "should continue normally, pause because rain is expected, or resume. "
            "Return ONLY valid JSON with these keys: action, pause_seconds, reason, "
            "confidence, farmer_message. action must be one of PAUSE_IRRIGATION, "
            "RESUME_IRRIGATION, or NO_ACTION. pause_seconds must be 0, 3600, 7200, "
            "10800, or 21600. Be conservative: if rain is likely soon, pause irrigation; "
            "if the source is unclear, use NO_ACTION."
        )
    )

    human_prompt = HumanMessage(
        content=(
            f"Crop: {crop}\n"
            f"Sensor data: {json.dumps(sensor_data, default=str)}\n"
            f"Weather source URL: {weather_url}\n"
            f"Weather source text:\n{source_text}"
        )
    )

    response: AIMessage = llm.invoke([system_prompt, human_prompt])
    decision = _json_from_text(response.content)

    allowed_actions = {"PAUSE_IRRIGATION", "RESUME_IRRIGATION", "NO_ACTION"}
    if decision.get("action") not in allowed_actions:
        decision["action"] = "NO_ACTION"

    allowed_pauses = {0, 3600, 7200, 10800, 21600}
    pause_seconds = int(decision.get("pause_seconds", 0) or 0)
    if pause_seconds not in allowed_pauses:
        pause_seconds = 0

    decision["pause_seconds"] = pause_seconds
    decision["source_url"] = weather_url
    decision["checked_at"] = datetime.now().isoformat(timespec="seconds")
    return decision


def get_default_thread_id():
    return datetime.now().strftime("crop-agent-%Y%m%d")