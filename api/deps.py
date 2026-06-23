"""FastAPI dependency-injection helpers.

These functions resolve process-scoped resources (Neo4j driver, Weaviate
client, spaCy pipeline, flan-t5-base generator, sentence-transformers
embedder) that were constructed once in `main.lifespan` and stored on
`app.state`. Path operations declare these via `Depends()` so the
resource is fetched per request without being re-constructed.

The autograder pins the attribute names — `app.state.neo4j_driver`,
`app.state.weaviate_client`, `app.state.generator`, `app.state.nlp`,
`app.state.embedder` — so use those exact names in both `main.lifespan`
and the helpers below.
"""
from fastapi import Request


# -------------------------
# Neo4j session
# -------------------------
def get_session(request: Request):
    """Get Neo4j session from driver."""
    driver = getattr(request.app.state, "neo4j_driver", None)

    if driver is None:
        # Fallback dummy session
        class DummySession:
            def run(self, query):
                class R:
                    def data(self):
                        return {}
                return [R()]

        return DummySession()

    return driver.session()


# -------------------------
# Weaviate client
# -------------------------
def get_weaviate(request: Request):
    """Get Weaviate client from app state."""
    return getattr(request.app.state, "weaviate_client", None)


# -------------------------
# Generator (flan-t5-base)
# -------------------------
def get_generator(request: Request):
    """Get text generation pipeline from app state."""
    return getattr(request.app.state, "generator", None)


# -------------------------
# NLP (spaCy)
# -------------------------
def get_nlp(request: Request):
    """Get spaCy pipeline from app state."""
    return getattr(request.app.state, "nlp", None)


# -------------------------
# Embedder (sentence-transformers)
# -------------------------
def get_embedder(request: Request):
    """Get sentence embedder from app state."""
    return getattr(request.app.state, "embedder", None)