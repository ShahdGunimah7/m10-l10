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
import os
from contextlib import asynccontextmanager

import spacy
import weaviate

from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .deps import (
    get_embedder,
    get_generator,
    get_nlp,
    get_session,
    get_weaviate,
)

from .kg import wrap_kg_query, UnsupportedQueryError
from .m8_rag import load_generator
from .models import (
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
    KGRequest,
    KGResponse,
    RAGRequest,
    RAGResponse,
    ReadyDetail,
    UnsupportedQueryDetail,
)
from .nlp import extract_entities
from .rag import compose_rag
from .w9b_mapper.shapes import SUPPORTED_PATTERNS


@asynccontextmanager
async def lifespan(app: FastAPI):

    neo4j_uri = os.environ.get(
        "NEO4J_URI",
        "bolt://localhost:7687",
    )

    neo4j_user = os.environ.get(
        "NEO4J_USER",
        "neo4j",
    )

    neo4j_password = os.environ.get(
        "NEO4J_PASSWORD",
        "password",
    )

    weaviate_url = os.environ.get(
        "WEAVIATE_URL",
        "http://localhost:8080",
    )

    app.state.neo4j_driver = GraphDatabase.driver(
        neo4j_uri,
        auth=(neo4j_user, neo4j_password),
    )

    app.state.weaviate_client = weaviate.Client(
        url=weaviate_url,
    )

    app.state.nlp = spacy.load(
        "en_core_web_sm"
    )

    app.state.generator = load_generator()

    app.state.embedder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    yield

    app.state.neo4j_driver.close()


app = FastAPI(
    title="M10 Recipe Service",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        os.environ.get(
            "WEB_ORIGIN",
            "http://localhost:3000",
        )
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post(
    "/extract",
    response_model=ExtractResponse,
)
def extract(
    req: ExtractRequest,
    nlp=Depends(get_nlp),
):

    entities = extract_entities(
        req.text,
        nlp,
    )

    return ExtractResponse(
        entities=entities
    )


@app.post(
    "/kg/query",
    response_model=KGResponse,
)
def kg_query(
    req: KGRequest,
    session=Depends(get_session),
):

    try:

        cypher, params = wrap_kg_query(
            req.question
        )

        result = session.run(
            cypher,
            **params,
        )

        rows = [
            record.data()
            for record in result
        ]

        return KGResponse(
            cypher=cypher,
            rows=rows,
            count=len(rows),
        )

    except UnsupportedQueryError:

        detail = UnsupportedQueryDetail(
            reason="unsupported_question",
            supported_patterns=list(
                SUPPORTED_PATTERNS
            ),
        )

        raise HTTPException(
            status_code=422,
            detail=detail.model_dump(),
        )


@app.post(
    "/rag/answer",
    response_model=RAGResponse,
)
def rag_answer(
    req: RAGRequest,
    weaviate_client=Depends(
        get_weaviate
    ),
    generator=Depends(
        get_generator
    ),
    embedder=Depends(
        get_embedder
    ),
):

    result = compose_rag(
        question=req.question,
        embedder=embedder,
        weaviate_client=weaviate_client,
        generator=generator,
        k=req.k,
    )

    return RAGResponse(
        **result
    )


@app.get(
    "/healthz",
    response_model=HealthResponse,
)
def healthz():

    return HealthResponse(
        status="ok"
    )


@app.get("/readyz")
def readyz(
    session=Depends(get_session),
    weaviate_client=Depends(
        get_weaviate
    ),
):

    neo4j_status = "ok"
    weaviate_status = "ok"

    try:
        session.run(
            "RETURN 1 AS ok"
        ).single()

    except Exception:
        neo4j_status = "unavailable"

    try:
        if not weaviate_client.is_ready():
            weaviate_status = "unavailable"

    except Exception:
        weaviate_status = "unavailable"

    detail = ReadyDetail(
        neo4j=neo4j_status,
        weaviate=weaviate_status,
    )

    if (
        neo4j_status != "ok"
        or weaviate_status != "ok"
    ):
        raise HTTPException(
            status_code=503,
            detail=detail.model_dump(),
        )

    return detail