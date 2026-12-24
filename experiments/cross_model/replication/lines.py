"""Lossless transport for line-sensitive drafts."""

from pydantic import BaseModel, Field, model_validator

INSTRUCTION = 'Return a JSON object with lines, one string per physical source line. Preserve leading spaces. No line breaks inside a string. Example: {"lines":["def f(x):","    return x + 1"]}.'


class LineDraft(BaseModel, extra="forbid"):
    lines: list[str] = Field(min_length=1, max_length=512)

    @model_validator(mode="after")
    def validate_lines(self):
        if any("\n" in line or "\r" in line or "\x00" in line for line in self.lines):
            raise ValueError("Expected separate source lines")
        if not self.content.strip() or len(self.content) > 16000:
            raise ValueError("Empty or oversized source")
        return self

    @property
    def content(self) -> str:
        return "\n".join(self.lines)
