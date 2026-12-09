"""Conversation state and context handling for the Research Copilot.

Multi-turn retrieval has a specific failure mode: a follow-up such as "what
about wheat?" is almost meaningless as a standalone retrieval query, because
the subject lives in the previous turn. ``build_retrieval_query`` addresses
this by condensing recent turns into the query actually embedded, while the
user still sees their own words.

History is capped so the prompt cannot grow without bound across a long
session.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

logger = logging.getLogger(__name__)

Role = Literal["user", "assistant"]

MAX_HISTORY_TURNS = 12
CONTEXT_TURNS_FOR_RETRIEVAL = 2

# Phrases that signal a question depends on what came before.
_FOLLOWUP_MARKERS = re.compile(
    r"\b(it|its|that|this|those|these|they|them|the same|also|too|instead|"
    r"what about|how about|and |compare|versus|vs\.?)\b",
    re.IGNORECASE,
)


@dataclass
class Citation:
    marker: int
    doc_id: str
    title: str
    section: str
    page_number: int
    source_filename: str
    source_path: str
    snippet: str
    similarity: float

    @property
    def reference(self) -> str:
        return f"[{self.marker}]"

    @property
    def location(self) -> str:
        bits = [b for b in (self.section, f"p.{self.page_number}") if b]
        return ", ".join(bits)


@dataclass
class Turn:
    role: Role
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    citations: list[Citation] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    setup: str | None = None
    generated: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Conversation:
    turns: list[Turn] = field(default_factory=list)

    # ---- mutation ----

    def add_user(self, content: str) -> Turn:
        turn = Turn(role="user", content=content.strip())
        self.turns.append(turn)
        self._trim()
        return turn

    def add_assistant(
        self,
        content: str,
        *,
        citations: list[Citation] | None = None,
        retrieved_ids: list[str] | None = None,
        setup: str | None = None,
        generated: bool = True,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Turn:
        turn = Turn(
            role="assistant",
            content=content,
            citations=citations or [],
            retrieved_ids=retrieved_ids or [],
            setup=setup,
            generated=generated,
            error=error,
            metadata=metadata or {},
        )
        self.turns.append(turn)
        self._trim()
        return turn

    def clear(self) -> None:
        self.turns.clear()

    def _trim(self) -> None:
        """Keep the most recent turns only, preserving user/assistant pairing."""
        limit = MAX_HISTORY_TURNS * 2
        if len(self.turns) > limit:
            self.turns = self.turns[-limit:]

    # ---- inspection ----

    @property
    def is_empty(self) -> bool:
        return not self.turns

    @property
    def user_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "user"]

    @property
    def last_user_message(self) -> str | None:
        for turn in reversed(self.turns):
            if turn.role == "user":
                return turn.content
        return None

    def recent_pairs(self, n: int) -> list[Turn]:
        return self.turns[-(n * 2) :] if n > 0 else []

    # ---- prompt construction ----

    def build_retrieval_query(self, question: str) -> tuple[str, bool]:
        """Produce the query actually embedded for retrieval.

        Returns ``(query, was_expanded)``. The question is prepended to prior
        context rather than appended so it dominates the embedding, and the
        result is truncated to keep it closer to the short-query profile the
        prefixes are designed for.
        """
        question = question.strip()
        if not self.turns or not _looks_like_followup(question):
            return question, False

        prior_questions = [
            t.content for t in self.turns if t.role == "user"
        ][-CONTEXT_TURNS_FOR_RETRIEVAL:]

        if not prior_questions:
            return question, False

        context = " ".join(prior_questions)
        expanded = f"{question} {context}"
        words = expanded.split()
        if len(words) > 40:
            expanded = " ".join(words[:40])
        return expanded, True

    def build_history_prompt(self, max_pairs: int = 3) -> str:
        """Prior turns rendered for the model, with citations stripped."""
        recent = self.recent_pairs(max_pairs)
        if not recent:
            return ""
        lines = []
        for turn in recent:
            speaker = "Researcher" if turn.role == "user" else "Assistant"
            body = turn.content.strip()
            if turn.role == "assistant":
                body = re.sub(r"\[\d+\]", "", body)
                if len(body) > 600:
                    body = body[:600].rsplit(" ", 1)[0] + "..."
            lines.append(f"{speaker}: {body}")
        return "\n".join(lines)


def _looks_like_followup(question: str) -> bool:
    """Whether a question probably refers to earlier turns."""
    words = question.split()
    if len(words) <= 3:
        return True
    return bool(_FOLLOWUP_MARKERS.search(question))
