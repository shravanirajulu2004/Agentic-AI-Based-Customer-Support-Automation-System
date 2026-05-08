# Support Agent

A multi-agent customer support escalation system that classifies tickets, searches a knowledge base, drafts responses, and escalates when needed. It runs with CrewAI by default and keeps LangGraph as a fallback orchestration path.

## Features

- Multi-agent pipeline with structured outputs and escalation logic
- Knowledge base retrieval with persistent vector storage
- Human handoff brief generation for escalations
- SQLite-backed CRM memory for customers, tickets, and feedback
- Streamlit UI with full verbose pipeline logging

## Architecture

- Default orchestrator: CrewAI pipeline in [orchestrator_crewai.py](orchestrator_crewai.py)
- Fallback orchestrator: LangGraph pipeline in [orchestrator.py](orchestrator.py)
- Web UI: Streamlit app in [main.py](main.py)

## Agents

- Ticket Reader: classify and summarize incoming tickets
- Planner: decide the next agent to run
- KB Search: retrieve relevant knowledge base context
- Resolution: draft a grounded response
- Critic: quality gate and replan when needed
- Sentiment Escalation: score frustration and apply escalation rules
- Human Handoff: produce a structured escalation brief
- CRM Logger: persist outcomes and update history

## Data and Storage

- Knowledge base content lives under [data/knowledge_base](data/knowledge_base)
- ChromaDB persistence is stored under [chroma_db](chroma_db)
- Customer, ticket, and feedback history is stored in a local SQLite database

## Setup

1) Create and activate a virtual environment.
2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) Set environment variables:

```bash
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama3-70b-8192
USE_CREWAI=true
CREWAI_VERBOSE=true
```

DESK_EMAIL=you@example.com
```

## Run the App

```bash
streamlit run main.py
```

Use the sidebar button to build or rebuild the knowledge base index.

## Run the Test Suite

```bash
python tests/test_tickets.py
```

## Configuration

All tunable settings and thresholds are defined in [config.py](config.py).
