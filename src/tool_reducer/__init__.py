"""tool-reducer: any number of tools behind just two (search_tools, execute_tool)."""
from .config import Config, ConfigError
from .library import ToolReducer
from .trim import BatchToolCallTrimmer, ToolCallTrimmer

__all__ = ["ToolReducer", "ToolCallTrimmer", "BatchToolCallTrimmer", "MCPGateway", "Config", "ConfigError"]
__version__ = "7.0.0"


def __getattr__(name):  # the gateway needs the optional [gateway] extra
    if name == "MCPGateway":
        from .engine import MCPGateway

        return MCPGateway
    raise AttributeError(name)
