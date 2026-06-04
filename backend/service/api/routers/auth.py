from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from service.api.schemas.auth import LoginRequest, RegisterRequest, Token
from service.api.schemas.user import UserResponse
from service.core.security import create_access_token, verify_password
from service.db.session import get_db
from service.db.models import User
from service.services.auth_service import create_user, authenticate_user

router = APIRouter()


@router.post("/register", response_model=UserResponse)
def register(request: RegisterRequest, db: Session = Depends(get_db)):
    existing_user = db.query(User).filter(User.email == request.email).first()
    if existing_user:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Email already registered")

    user = create_user(db, request)
    return user


@router.post("/login", response_model=Token)
def login(request: LoginRequest, db: Session = Depends(get_db)):
    user = authenticate_user(db, request.email, request.password)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    access_token = create_access_token(subject=user.id)
    return {"access_token": access_token, "token_type": "bearer"}
