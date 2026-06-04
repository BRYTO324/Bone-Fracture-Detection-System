from pathlib import Path
from pydantic import BaseSettings, AnyHttpUrl

BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):
    project_name: str = "MediScan"
    api_version: str = "v1"
    secret_key: str = "CHANGE_THIS_SECRET_KEY"
    access_token_expire_minutes: int = 60
    database_url: str = "sqlite:///./backend.db"
    uploads_dir: str = str(BASE_DIR.parent / "uploads")
    output_dir: str = str(BASE_DIR.parent / "results")
    model_path: str = str(BASE_DIR.parent / "models" / "model.pt")
    model_input_size: tuple[int, int] = (224, 224)
    model_labels: list[str] = ["no_fracture", "fracture"]
    allowed_origins: list[AnyHttpUrl] = ["http://localhost", "http://localhost:8000"]

    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
