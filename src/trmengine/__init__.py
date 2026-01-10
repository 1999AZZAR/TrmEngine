"""
TrmEngine - The Recursive Reasoning Engine

A high-precision logic offloading server that replaces verbose Chain-of-Thought
(CoT) with high-speed latent recursion using Samsung's Tiny Recursive Model.
"""

from .core import TRMLogicCore, TextLatentBridge
from .server import MCPServer

def get_mcp_server():
    """Get an MCP server instance."""
    return MCPServer()

__version__ = "0.1.0"
__author__ = "1999AZZAR"
__email__ = "azzar.mr.zs@gmail.com"

__all__ = [
    "TRMLogicCore",
    "TextLatentBridge",
    "MCPServer",
    "get_mcp_server"
]