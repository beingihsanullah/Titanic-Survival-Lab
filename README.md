# Titanic Survival Lab

An AI-powered Titanic survival prediction project that combines Machine Learning, a Python-based MCP server, n8n workflows, and a web interface.

## Live Website

https://titanic-survival-lab.ai.studio

## Project Overview

Titanic Survival Lab allows users to explore Titanic passenger survival predictions. A user can provide passenger details and receive a survival prediction from the trained machine learning model. The n8n AI agent can use tools exposed by the MCP server to answer questions and request predictions.

## Technologies

- Python
- Machine Learning
- Pandas and Joblib
- MCP (Model Context Protocol)
- n8n
- Google AI Studio (web interface)

## Project Files

The repository contains the following project files:

- `server.py` — Python MCP server and tool definitions.
- `app.py` — Python application entry point for the MCP server.
- `MCP-Server-Titanic.json` — Exported n8n workflow for the MCP server tools.
- `MCP-Client-Titanic.json` — Exported n8n workflow for the AI agent and MCP client.
- Dataset file — Dataset used by the project.

The dataset filename may be different in this repository. The machine-learning model file (`titanic_model.pkl`) is also required by the backend if `server.py` loads it. Make sure that file is included if you intend others to run the backend.

## Architecture

1. The web interface collects a user's question or passenger details.
2. The n8n AI agent processes the request.
3. The n8n MCP Client connects to the Python MCP server.
4. The MCP server exposes tools that the agent can call.
5. The prediction tool uses the trained machine-learning model and dataset to return a result.

## Running the Project

The Python backend requires its Python dependencies and the model/data files referenced by the code. The n8n workflows must be imported into an n8n instance and configured with the required credentials and connection URLs.

Do not publish API keys, passwords, access tokens, `.env` files, or private credentials in this repository.

## Notes

- The deployed website is available at the link above.
- The n8n workflow JSON files are provided for reference and workflow import.
- Update this README if filenames, setup steps, or deployment links change.
