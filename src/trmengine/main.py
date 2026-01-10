#!/usr/bin/env python3
"""
TrmEngine Main Entry Point

Run the TrmEngine MCP server for recursive reasoning.
"""

import sys
import os
import asyncio
from .server import server


def main():
    """Main entry point for TrmEngine MCP server."""
    print("Starting TrmEngine - The Recursive Reasoning Engine")
    print(f"Model Path: {os.getenv('TRM_MODEL_PATH', 'default (functional)')}")
    print(f"Recursion Limit: {os.getenv('RECURSION_LIMIT', '16')}")
    print(f"Embedding Dimensions: {os.getenv('EMBEDDING_DIM', '512')}")
    print("-" * 50)

    try:
        asyncio.run(server.run_stdio_server())
    except KeyboardInterrupt:
        print("\nShutting down TrmEngine...")
        sys.exit(0)
    except Exception as e:
        print(f"Error running TrmEngine: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()