# MediScan Backend

This directory contains the modular FastAPI backend for the MediScan project.

## Run locally

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r ..\requirements.txt
   ```

2. Copy `.env.example` to `.env` and update values.

3. Start the API from the `backend` folder:
   ```bash
   uvicorn service.main:app --reload --host 0.0.0.0 --port 8000
   ```

## Docker

From the repository root:
```bash
cd backend
docker build -f docker/Dockerfile -t mediscan-backend .
docker run -p 8000:8000 mediscan-backend
```
