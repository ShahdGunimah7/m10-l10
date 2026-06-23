"""Wraps the vendored W9B deterministic NL→Cypher mapper.

The mapper itself is vendored under `w9b_mapper/` and must not be
modified. This module provides the thin function the path operation
calls.
"""
from .w9b_mapper.mapper import map_question
from .w9b_mapper.errors import UnsupportedQueryError


def wrap_kg_query(question: str):
    return map_question(question)
