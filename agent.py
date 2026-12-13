"""Campus Mart assistant: one RAG tool + one MCP tool + a grounded agent.

Run from this folder:  python agent.py
"""
import asyncio
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

HERE = Path(__file__).parent

# ---- Models: use the same ones as your course project --------------------
# Ollama (local):  ollama pull qwen3.5:4b   and   ollama pull nomic-embed-text
# Gemini (cloud):  CHAT_PROVIDER = "google_genai", set the GOOGLE_API_KEY variable
CHAT_MODEL = "qwen3.5:4b"
CHAT_PROVIDER = "ollama"
EMBED_MODEL = "nomic-embed-text"
EMBED_PROVIDER = "ollama"

# ---- Step 2: RAG over the store policy -----------------------------------
text = (HERE / "data" / "store_policy.txt").read_text(encoding="utf-8")

# TODO 1
chunks = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50).split_text(text)

embeddings = init_embeddings(model=EMBED_MODEL, provider=EMBED_PROVIDER)

# TODO 2
store = InMemoryVectorStore.from_texts(chunks, embeddings)


@tool
def search_policy(query: str) -> str:
    """Search the Campus Mart store policy: opening hours, returns, refunds,
    home delivery and fees, payment methods, loyalty points, damaged products."""
    # TODO 3
    docs = store.similarity_search(query, k=3)
    return "\n---\n".join(doc.page_content for doc in docs)


# ---- Step 4: the agent -----------------------------------------------------
SYSTEM_PROMPT = """You are the customer assistant of Campus Mart supermarket.
- Store rules (hours, returns, refunds, delivery, payment, loyalty, damaged items): call search_policy.
- Stock availability, item sizes, or prices: call check_stock.
- A question with two parts: use a tool for each part.
- Use only facts returned by the tools. Copy numbers and prices exactly.
- Keep answers to 1-2 short sentences.
- If neither tool can answer the question, reply with exactly:
  I don't know. Please ask at the customer counter."""

QUESTIONS = [
    "Can I return an opened packet of biscuits?",
    "Is rice in stock, and what is its price?",
    "My order is Rs. 2,500. Is home delivery free?",
    "Is milk available, and can I pay with JazzCash?",
    "Who is the owner of Campus Mart?",
]


async def ask(agent, question: str) -> None:
    result = await agent.ainvoke({"messages": [HumanMessage(question)]})
    tools_used = [
        call["name"]
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    print(f"\nQ: {question}")
    print(f"Tools used: {tools_used or 'none'}")
    print(f"A: {result['messages'][-1].text}")


async def main() -> None:
    mcp_client = MultiServerMCPClient(
        {
            "stock": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(HERE / "stock_server.py")],
                "cwd": HERE,
            }
        }
    )
    mcp_tools = await mcp_client.get_tools(server_name="stock")
    agent = create_agent(
        model=init_chat_model(CHAT_MODEL, model_provider=CHAT_PROVIDER),
        tools=[search_policy, *mcp_tools],
        system_prompt=SYSTEM_PROMPT,
    )
    for question in QUESTIONS:
        await ask(agent, question)


if __name__ == "__main__":
    asyncio.run(main())
