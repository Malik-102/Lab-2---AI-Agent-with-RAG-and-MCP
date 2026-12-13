# HCCDA-AI Final Lab 2 — Campus Mart Assistant

## Student Information
- **Name:** Usman
- **Roll Number:** 1053
- **Class:** Morning A Class

## Project Overview
Campus Mart Assistant is a grounded customer-support AI agent built with **LangChain**, **InMemoryVectorStore (RAG)**, and **FastMCP**. It routes customer queries across two data sources:
- **Store Policy (`search_policy` — RAG):** Retrieves rules on opening hours, returns, refunds, home delivery, payment methods, loyalty points, and damaged products from `data/store_policy.txt`.
- **Live Stock & Pricing (`check_stock` — MCP):** Queries real-time product availability, pack size, shelf quantity, and price in Rs. from `stock_server.py`.

## Project Structure
```text
supermarket_agent/
├── agent.py                # RAG setup, MCP client integration, and agent runner
├── stock_server.py         # FastMCP server exposing the check_stock tool
├── data/
│   └── store_policy.txt    # Store rules and policies (RAG knowledge base)
├── screenshots/            # Terminal output screenshots for all 5 test questions
└── README.md               # Lab documentation and student details