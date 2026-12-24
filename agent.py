"""The AI research agent: one agent, one search tool, one task."""
import os
from datetime import date

# Turn off CrewAI's usage tracking (must be set before importing crewai)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from ddgs import DDGS

MODEL = "openai/gpt-oss-120b"
GROQ_URL = "https://api.groq.com/openai/v1"


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=4)
    except Exception as error:
        return f"Search failed: {error}"

    if not results:
        return "No results found. Try a different query."

    # Keep results short so we stay inside Groq's free token limit
    return "\n\n".join(
        f"Title: {r.get('title', '')}\n"
        f"URL: {r.get('href', '')}\n"
        f"Summary: {r.get('body', '')[:300]}"
        for r in results
    )


def run_research(topic: str, api_key: str) -> str:
    """Research a topic and return a Markdown report."""
    # Groq speaks the same "language" as OpenAI, so we use
    # CrewAI's OpenAI connector and point it at Groq's address.
    llm = LLM(
        model=MODEL,
        provider="openai",
        base_url=GROQ_URL,
        api_key=api_key,
        temperature=0.2,
        max_tokens=3000,
        max_retries=5,  # waits and retries if Groq says "slow down"
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Write accurate, clear research reports based on web sources",
        backstory="You are a careful researcher who never invents facts or links.",
        tools=[web_search],
        llm=llm,
        max_iter=5,
        max_rpm=10,
        allow_delegation=False,
        verbose=True,
    )

    task = Task(
        description=(
            f"Today is {date.today():%d %B %Y}. Research this topic: {topic}\n"
            "Use the web_search tool at most 2 times, then write the report. "
            "Use only information and URLs returned by the search. "
            "If the search fails, say so instead of writing from memory."
        ),
        expected_output=(
            "A Markdown report of 500 to 700 words with these sections: "
            "Title, Introduction, Key Findings, Analysis, Conclusion, "
            "and Sources (a list of the URLs used)."
        ),
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[task])
    return crew.kickoff().raw
