# RealAgentB

RealAgentB is a multi-agent bus disruption management system designed for real-time bus breakdown scenarios. The project combines a Streamlit frontend, a Python backend for dispatch logic, and a FastAPI service for storing and querying operational data from a local SQLite database.

## Project Overview

This system helps simulate and manage bus breakdown events by:
- monitoring live bus positions,
- estimating passenger load and occupancy,
- selecting replacement buses,
- identifying checkpoint stops and destination routes,
- and generating backup dispatch recommendations in near real time.

## Architecture

- Frontend: Streamlit app for visual monitoring and dispatch interaction
- Backend: Python logic for route analysis, bus matching, and agent-based decision support
- FastAPI service: API layer for logging and retrieving bus/stop data from SQLite
- Secrets: DeepSeek and related keys are loaded from a local secrets file

## Repository Structure

```text
RealAgentB/
├── Backend.py
├── Frontend.py
├── requirements.txt
├── secrets.toml
├── README.md
├── fastapi/
│   ├── main2.py
│   └── Setup for FastAPI backend.txt
└── .gitignore
```

## Prerequisites

Make sure you have Python 3.10+ installed.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Environment Setup

1. Create a virtual environment (recommended):

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create your local secrets file from the example:

```bash
copy secrets.example.toml secrets.toml
```

Then fill in your API keys:

```toml
[DEEPSEEK_API_KEY]
value = "your-deepseek-api-key"

[TOMTOM_API_KEY]
value = "your-tomtom-key"
```

## Running the Application

### Streamlit frontend

```bash
streamlit run Frontend.py
```

### FastAPI backend

```bash
uvicorn fastapi.main2:app --reload
```

## Notes

- The FastAPI service currently uses a SQLite database file named rapidkl.db.
- The Streamlit app expects your secret values to be available through Streamlit secrets.
- If the live GTFS feed is unavailable, the app can fall back to demo or synthetic data.

## Future Improvements

- Add Docker support
- Add automated tests
- Improve database schema and logging
- Add deployment instructions for cloud hosting

## License

This project is intended for academic and experimental use.
