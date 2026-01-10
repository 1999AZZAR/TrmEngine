#!/usr/bin/env python3
"""
TrmEngine Main Entry Point

Run the TrmEngine MCP server for recursive reasoning.
"""

import sys
import os
import asyncio
from . import get_mcp_server


def main():
    """Main entry point for TrmEngine MCP server."""
    # Log to stderr to avoid interfering with JSON-RPC on stdout
    print("Starting TrmEngine - The Recursive Reasoning Engine", file=sys.stderr)
    print(f"Model Path: {os.getenv('TRM_MODEL_PATH', 'default (functional)')}", file=sys.stderr)
    print(f"Recursion Limit: {os.getenv('RECURSION_LIMIT', '16')}", file=sys.stderr)
    print(f"Embedding Dimensions: {os.getenv('EMBEDDING_DIM', '512')}", file=sys.stderr)
    print("-" * 50, file=sys.stderr)

    try:
        server = get_mcp_server()
        asyncio.run(server.run_stdio_server())
    except KeyboardInterrupt:
        print("\nShutting down TrmEngine...", file=sys.stderr)
        sys.exit(0)
    except Exception as e:
        print(f"Error running TrmEngine: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()