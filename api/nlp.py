"""spaCy-backed entity extraction.

Used by the /extract path operation. The spaCy pipeline is constructed
once in `main.lifespan` and resolved via `Depends(get_nlp)` — do not
load the pipeline inside this module's functions.
"""
from .models import Entity


def extract_entities(text: str, nlp) -> list[Entity]:
    doc = nlp(text)

    entities = [
        Entity(
            text=ent.text,
            label=ent.label_,
            start=ent.start_char,
            end=ent.end_char,
        )
        for ent in doc.ents
    ]

    entities.sort(key=lambda e: e.start)

    return entities
