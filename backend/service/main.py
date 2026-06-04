from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from service.api.routers import auth, cases, predictions, users
from service.core.logger import setup_logging
from service.config import settings

setup_logging()

app = FastAPI(
    title="MediScan Clinical AI API",
    version="0.1.0",
    description="Backend API for explainable bone fracture analysis with user roles, case management, and model explainability."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/v1/health", tags=["system"])
async def health_check():
    return {"status": "healthy", "service": "MediScan API"}

@app.get("/api/v1/status", tags=["system"])
async def status():
    return {"status": "ok", "message": "Backend is running"}

app.include_router(auth.router, prefix="/api/v1/auth", tags=["auth"])
app.include_router(users.router, prefix="/api/v1/users", tags=["users"])
app.include_router(cases.router, prefix="/api/v1/cases", tags=["cases"])
app.include_router(predictions.router, prefix="/api/v1/predictions", tags=["predictions"])

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": "Unexpected server error", "error": str(exc)}
    )
