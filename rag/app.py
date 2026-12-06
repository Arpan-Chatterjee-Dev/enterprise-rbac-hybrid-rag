from contextlib import asynccontextmanager
from pathlib import Path
from ingestor import DocumentIngestor
from retriever import DocumentRetriever
from langchain_qdrant import FastEmbedSparse,QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance,VectorParams,SparseVectorParams,Modifier
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from fastapi import FastAPI, Depends, HTTPException, status, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import logging
import time
from datetime import datetime, timedelta, timezone
import pandas as pd
import json
import os
from jwt import encode, decode, ExpiredSignatureError, InvalidTokenError
from dto.user import User
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
load_dotenv(PROJECT_DIR / ".env")

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("counselbot")

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")
if not JWT_SECRET_KEY:
    raise RuntimeError("JWT_SECRET_KEY is required")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_HOURS = 24

security = HTTPBearer()

DATASET_DIR = PROJECT_DIR / "veridian_legal_dataset"
USERS_SEED_PATH = DATASET_DIR / "users_seed.json"
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"
collection_name="veridian_legal"
SPARSE_VECTOR_NAME="veridian_legal_sparse"
DOC_PATH="../veridian_legal_dataset/"

def create_access_token(user: User) -> str:
    """Create JWT token for authenticated user"""
    expiration = datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRATION_HOURS)
    payload = {
        "sub": user.username,
        "role": user.role,
        "matters": user.matters,
        "display_name": user.display_name,
        "exp": expiration
    }
    token = encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return token

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> User:
    """Verify JWT token and return current user"""
    token = credentials.credentials
    try:
        payload = decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        username: str = payload.get("sub")
        role: str = payload.get("role")
        matters: list = payload.get("matters")
        display_name: str = payload.get("display_name")

        if not isinstance(username, str) or not isinstance(role, str):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token claims"
            )
        if not isinstance(matters, list) or not all(isinstance(matter, str) for matter in matters):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token claims"
            )

        return User(username, "", display_name, role, matters)

    except ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired"
        )
    except InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )

def load_users()->{str,User}:
    users:dict[str,User] ={}
    df=pd.read_json(USERS_SEED_PATH)
    users={user_row["username"]:User(user_row["username"],user_row["password"],user_row["display_name"],user_row["role"],user_row["matters"]) 
                 for _,user_row in df.iterrows()}
    return users   

def load_utterances()->dict:
    with open(PROJECT_DIR / "rag"/ "utterances.json", "r", encoding="utf-8") as f:
     data = json.load(f)
    sql_utterances = [
    u for category in data["sql_rag"].values() for u in category
    ]
    vector_utterances = [
    u for category in data["vector_rag"].values() for u in category
  ]
    return {"sql_utterance":sql_utterances,"vector_utterances":vector_utterances}
       
@asynccontextmanager
async def setup(app:FastAPI):
 app.state.users=load_users()
 app.state.client=QdrantClient(path="/local/vectorDb")
 app.state.dense_embedder=HuggingFaceEmbeddings(model_name = EMBED_MODEL,
                model_kwargs = {"device": "cpu"},
                encode_kwargs = {"normalize_embeddings": True})
 app.state.sparse_embedder=FastEmbedSparse(model_name="Qdrant/bm25",batch_size=32)
 if not app.state.client.collection_exists(collection_name=collection_name):
       app.state.client.create_collection(collection_name=collection_name,
                                 sparse_vectors_config={SPARSE_VECTOR_NAME:SparseVectorParams(modifier=Modifier.IDF)},
                                 vectors_config=VectorParams(distance=Distance.COSINE,size=len(app.state.dense_embedder.embed_query("test"))))
 app.state.vector_store= QdrantVectorStore(
               client=app.state.client,
               collection_name=collection_name,
               embedding=app.state.dense_embedder,
               sparse_embedding=app.state.sparse_embedder,
               retrieval_mode=RetrievalMode.HYBRID,
               sparse_vector_name=SPARSE_VECTOR_NAME,
           )
 app.state.utterances=load_utterances()
 yield
 app.state.client.close()
app= FastAPI(lifespan=setup) 

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "%s %s status=%s duration_ms=%s",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)


@app.post("/login")
def login(payload: LoginRequest):
    user = app.state.users.get(payload.username)
    if not user or user.password != payload.password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    token = create_access_token(user)
    return {
        "token": token,
        "user": {
            "username": user.username,
            "display_name": user.display_name,
            "role": user.role,
            "matters": user.matters,
        },
    }


@app.post("/chat")
def chat(payload: ChatRequest, current_user: User = Depends(get_current_user)):
    retriever = DocumentRetriever(
        app.state.client,
        app.state.vector_store,
        app.state.utterances,
    )
    try:
        answer, sources, retrieval_type, access_status = retriever.hybrid_search(
            current_user,
            payload.question,
        )
    except Exception:
        logger.exception("Chat request failed for user=%s", current_user.username)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process the question",
        )

    unique_sources = []
    seen_sources = set()
    for source in sources:
        key = (
            source.get("source_document"),
            source.get("section_title"),
            source.get("collection"),
        )
        if key not in seen_sources:
            seen_sources.add(key)
            unique_sources.append(source)

    logger.info(
        "chat user=%s role=%s type=%s status=%s",
        current_user.username,
        current_user.role,
        retrieval_type,
        access_status,
    )
    return {
        "answer": answer,
        "sources": unique_sources,
        "retrieval_type": retrieval_type,
        "role": current_user.role,
        "access_status": access_status,
    }


@app.get("/me")
def get_current_user_info(current_user: User = Depends(get_current_user)):
    accessible_collections = DocumentRetriever.ROLE_COLLECTIONS.get(
        current_user.role,
        [],
    )
    can_access_sql_rag = current_user.role in ["general_counsel", "corporate_counsel"]
    sql_tables = (
        ["litigation_cases"]
        if current_user.role == "general_counsel"
        else ["contracts_register"]
        if current_user.role == "corporate_counsel"
        else []
    )
    return {
        "username": current_user.username,
        "display_name": current_user.display_name,
        "role": current_user.role,
        "matters": current_user.matters,
        "accessible_collections": accessible_collections,
        "can_access_sql_rag": can_access_sql_rag,
        "sql_accessible_tables": sql_tables,
    }


@app.get("/collections/{role}")
def get_collections(role: str):
    if role not in DocumentRetriever.ROLE_COLLECTIONS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown role",
        )
    return {
        "role": role,
        "collections": DocumentRetriever.ROLE_COLLECTIONS[role],
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/ingest")
def ingest(current_user: User = Depends(get_current_user)):
    if current_user.role != "general_counsel":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only general_counsel may ingest documents",
        )
    ingestor = DocumentIngestor(
        app.state.client,
        app.state.dense_embedder,
        app.state.vector_store,
    )
    return ingestor.ingest_legal_docs()
