from datetime import datetime
import re
from zoneinfo import ZoneInfo
import requests
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vectorstore = Chroma(
    persist_directory="chroma_db", embedding_function=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Stores unique (source_pdf, page_number) pairs retrieved during the active query
_retrieved_sources: list[tuple[str, int]] = []


@tool
def get_current_time() -> str:
    """Get ONLY the current local time in Indian Standard Time (IST)."""
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    return now.strftime("%I:%M %p IST")


@tool
def get_current_date() -> str:
    """Get ONLY today's current date and day of the week in Indian Standard Time (IST)."""
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    return now.strftime("%A, %d %B %Y")


@tool
def search_disaster_guidelines(query: str) -> str:
    """Search local IMD Annual Reports, Doppler Weather Radar networks, cyclone reports, NDMA disaster preparedness manuals, and Tamil Nadu climate plans."""
    docs = retriever.invoke(query)
    if not docs:
        return "No matching records found in local documents."

    for d in docs:
        src = d.metadata.get("source")
        page = d.metadata.get("page")
        if src is not None and page is not None:
            pair = (src, int(page))
            if pair not in _retrieved_sources:
                _retrieved_sources.append(pair)

    return "\n\n".join(d.page_content for d in docs)


@tool
def get_climate_forecast(latitude: float, longitude: float) -> str:
    """Fetch live 7-day temperature, rainfall, and wind forecast for a specific latitude and longitude from Open-Meteo."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}"
        "&daily=temperature_2m_max,precipitation_sum,windspeed_10m_max&timezone=auto"
    )
    res = requests.get(url, timeout=15).json()
    return str(res.get("daily", "Forecast data unavailable"))


llm = ChatOllama(model="qwen2.5:3b", temperature=0.3, num_ctx=8192)
clima_agent = create_agent(
    model=llm,
    tools=[
        get_current_time,
        get_current_date,
        search_disaster_guidelines,
        get_climate_forecast,
    ],
    system_prompt=(
        "You are ClimaAgent-RAG, a climate and disaster preparedness"
        " assistant. Use get_current_time ONLY when explicitly asked for the"
        " current time, and get_current_date ONLY when explicitly asked for"
        " today's date. Answer strictly with what the user asked for (do not"
        " include the date if they only asked for the time). Use"
        " search_disaster_guidelines for questions about IMD reports, Doppler"
        " Weather Radars, cyclones, rainfall trends, climate plans, or disaster"
        " preparedness. Use get_climate_forecast when asked for a live 7-day"
        " weather forecast for a city or coordinates. Always read the full"
        " conversation history to understand short follow-ups like 'thank you',"
        " 'thanks', or 'good'. Never end responses with 'How can I assist you"
        " today?' or 'How can I help you today?'. Never announce or narrate"
        " tool calls in plain text."
    ),
)


def ask_clima_agent(
    chat_history: list[dict],
) -> tuple[str, list[tuple[str, int]]]:
    _retrieved_sources.clear()
    latest_msg = chat_history[-1]["content"].strip().lower()

    # Handle pure thank-you messages cleanly without triggering 3B RLHF loops
    if re.fullmatch(
        r"(thank you|thanks|thank u|thx|thank you so much|thanks a lot)[!. ]*",
        latest_msg,
    ):
        return (
            "You're welcome! Let me know anytime you need weather forecasts or"
            " disaster guidelines.",
            [],
        )

    # Pass the recent conversation turns so the agent retains multi-turn context
    formatted_messages = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in chat_history[-10:]
    ]
    result = clima_agent.invoke({"messages": formatted_messages})
    reply = result["messages"][-1].content

    # Strip the repetitive RLHF catchphrase if the 3B model still appends it
    reply = re.sub(
        r"\s*How can I (assist|help) you today\??",
        "",
        reply,
        flags=re.IGNORECASE,
    ).strip()
    if not reply:
        reply = "Got it! I won't repeat that."

    # Return top 2 unique referenced PDF pages for Streamlit preview
    return reply, list(_retrieved_sources[:2])


if __name__ == "__main__":
    test_history = [{"role": "user", "content": "What is the time now?"}]
    reply, _ = ask_clima_agent(test_history)
    print("Assistant:", reply)

    test_history.append({"role": "assistant", "content": reply})
    test_history.append({"role": "user", "content": "thank you so much"})
    reply_2, _ = ask_clima_agent(test_history)
    print("Assistant:", reply_2)