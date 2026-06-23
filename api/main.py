"""FastAPI application — recipe service.

This module wires the path operations, lifespan, and CORS middleware.

Discipline gates the autograder enforces:
- Neo4j driver, Weaviate client, spaCy pipeline, and the flan-t5-base
  generator are constructed exactly once per process inside `lifespan`.
- `CORSMiddleware` is registered with `allow_origins=[WEB_ORIGIN]`.
- `/extract`, `/kg/query`, `/rag/answer` use Pydantic shapes from
  `models.py` (no anonymous dicts; use Pydantic v2 idioms (model_dump, not the deprecated v1 serialization shortcut)).
- `/kg/query` converts `UnsupportedQueryError` to 422 with structured
  detail (`{"reason": "unsupported_question", "supported_patterns": [...]}`).
- `/readyz` probes Neo4j (`RETURN 1`) AND Weaviate (`client.is_ready()`)
  within 2 seconds; failure → 503.
- `/healthz` does NOT touch Neo4j or Weaviate.
"""
"""FastAPI application — recipe service.

This module wires the path operations, lifespan, and CORS middleware.
"""



"""FastAPI application — recipe service."""

import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    Entity,
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
    KGRequest,
    KGResponse,
    RAGRequest,
    RAGResponse,
    UnsupportedQueryDetail,
)

from .deps import (
    get_nlp,
    get_session,
    get_weaviate,
    get_embedder,
    get_generator,
)

from .auth import (
    verify_api_key,
    verify_jwt,
    create_access_token,
    LoginRequest,
)

# =========================================================
# DEV USERS
# =========================================================
DEV_USERS = {
    "admin": "admin",
    "demo": "demo",
    "stretch": "stretch",
}

# =========================================================
# LIFESPAN
# =========================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    import spacy
    from sentence_transformers import SentenceTransformer
    import weaviate
    from neo4j import GraphDatabase
    from transformers import pipeline

    app.state.nlp = spacy.load("en_core_web_sm")
    app.state.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    try:
        app.state.neo4j_driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            auth=(
                os.getenv("NEO4J_USER", "neo4j"),
                os.getenv("NEO4J_PASSWORD", "password"),
            ),
        )
    except Exception:
        app.state.neo4j_driver = None

    try:
        app.state.weaviate_client = weaviate.Client("http://localhost:8080")
    except Exception:
        app.state.weaviate_client = None

    try:
        app.state.generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
        )
    except Exception:
        app.state.generator = None

    yield

    if getattr(app.state, "neo4j_driver", None):
        app.state.neo4j_driver.close()


app = FastAPI(lifespan=lifespan)

WEB_ORIGIN = os.getenv("WEB_ORIGIN", "http://localhost:3000")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[WEB_ORIGIN],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# LOGIN
# =========================================================
@app.post("/auth/login")
def login(body: LoginRequest):
    if body.username in DEV_USERS and DEV_USERS[body.username] == body.password:
        token = create_access_token(subject=body.username)
        return {
            "access_token": token,
            "token_type": "bearer",
        }

    raise HTTPException(status_code=401, detail="Invalid credentials")


# =========================================================
# AUTH GATE (API KEY OR JWT)
# =========================================================
def require_auth(
    api_key=Depends(verify_api_key),
    jwt_payload=Depends(verify_jwt),
):
    if api_key:
        return {"api_key": api_key}

    if jwt_payload:
        return jwt_payload

    raise HTTPException(status_code=401, detail="Unauthorized")


# =========================================================
# JWT ONLY (ADMIN)
# =========================================================
def require_jwt(payload=Depends(verify_jwt)):
    if not payload:
        raise HTTPException(status_code=401, detail="JWT required")
    return payload


# =========================================================
# ADMIN
# =========================================================
@app.get("/admin/echo")
def admin_echo(payload=Depends(require_jwt)):
    return payload


# =========================================================
# EXTRACT
# =========================================================
@app.post("/extract", response_model=ExtractResponse)
def extract(
    req: ExtractRequest,
    nlp=Depends(get_nlp),
    _auth=Depends(require_auth),
):
    doc = nlp(req.text)

    return ExtractResponse(
        entities=[
            Entity(
                text=e.text,
                label=e.label_,
                start=e.start_char,
                end=e.end_char,
            )
            for e in doc.ents
        ]
    )


# =========================================================
# KG QUERY
# =========================================================
@app.post("/kg/query", response_model=KGResponse)
def kg_query(
    req: KGRequest,
    session=Depends(get_session),
    _auth=Depends(require_auth),
):
    from .kg import map_question_to_cypher, UnsupportedQueryError

    try:
        cypher = map_question_to_cypher(req.question)
        rows = [r.data() for r in session.run(cypher)]

        return KGResponse(
            cypher=cypher,
            rows=rows,
            count=len(rows),
        )

    except UnsupportedQueryError as e:
        raise HTTPException(
            status_code=422,
            detail=UnsupportedQueryDetail(
                reason="unsupported_question",
                supported_patterns=e.supported_patterns,
            ).model_dump(),
        )


# =========================================================
# RAG
# =========================================================
@app.post("/rag/answer", response_model=RAGResponse)
def rag_answer(
    req: RAGRequest,
    weaviate_client=Depends(get_weaviate),
    generator=Depends(get_generator),
    embedder=Depends(get_embedder),
    _auth=Depends(require_auth),
):
    from .rag import answer_question

    return answer_question(
        question=req.question,
        weaviate_client=weaviate_client,
        generator=generator,
        embedder=embedder,
    )


# =========================================================
# HEALTH
# =========================================================
@app.get("/healthz", response_model=HealthResponse)
def healthz():
    return HealthResponse(status="ok")


# =========================================================
# READYZ
# =========================================================
@app.get("/readyz")
def readyz(
    session=Depends(get_session),
    weaviate_client=Depends(get_weaviate),
):
    failed = []

    try:
        session.run("RETURN 1")
    except Exception:
        failed.append("neo4j")

    try:
        if weaviate_client and not weaviate_client.is_ready():
            failed.append("weaviate")
    except Exception:
        failed.append("weaviate")

    if failed:
        raise HTTPException(status_code=503, detail={"not_ready": failed})

    return {"status": "ready"}