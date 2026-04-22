"""Chat-app integration. Each adapter maps platform-specific webhook payloads
into a common IncomingMessage shape, and formats outbound text back."""
from .core import AgentApp, ChatAdapter, IncomingMessage, OutgoingMessage

try:
    from .server import make_server  # noqa: F401
except ImportError:
    make_server = None  # type: ignore

__all__ = ["AgentApp", "ChatAdapter", "IncomingMessage", "OutgoingMessage", "make_server"]
