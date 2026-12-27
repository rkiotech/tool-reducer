from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ToolRecord:
    """One MCP tool as stored in the index. `id` is "<server>.<tool>"."""

    id: str
    server: str
    name: str
    description: str
    input_schema: dict
    annotations: dict = field(default_factory=dict)
    texts: list[str] = field(default_factory=list)  # what gets embedded
    fingerprint: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
