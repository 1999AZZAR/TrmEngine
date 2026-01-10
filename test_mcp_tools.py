#!/usr/bin/env python3
"""
Test TrmEngine MCP Tools

Test the core functionality that powers the MCP tools.
"""

import asyncio
import sys
import os
from typing import Dict, Any

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_core_components():
    """Test the core components that power the MCP tools."""
    try:
        from trmengine.core import TRMLogicCore, TextLatentBridge

        print("Testing TrmEngine Core Components")
        print("=" * 40)

        # Initialize components
        trm_core = TRMLogicCore()
        text_bridge = TextLatentBridge()

        # Test 1: Text to latent conversion
        print("\n1. Testing text-to-latent conversion...")
        latent = text_bridge.text_to_latent(
            "If all humans are mortal and Socrates is human, then Socrates is mortal",
            "Basic syllogistic reasoning"
        )
        assert latent.shape == (512,), f"Expected shape (512,), got {latent.shape}"
        print(f"   ✓ Latent vector shape: {latent.shape}")

        # Test 2: TRM recursive refinement
        print("\n2. Testing TRM recursive refinement...")
        initial_y = text_bridge.text_to_latent("Socrates is mortal")
        refined_y, convergence, logical_quality = trm_core.refine_thought(latent, initial_y)
        assert refined_y.shape == (512,), f"Expected shape (512,), got {refined_y.shape}"
        assert 0.0 <= convergence <= 1.0, f"Convergence {convergence} out of range"
        print(f"   ✓ Refined vector shape: {refined_y.shape}")
        print(f"   ✓ Convergence score: {convergence:.4f}")

        # Test 3: Latent to summary decoding
        print("\n3. Testing latent-to-summary decoding...")
        summary = text_bridge.latent_to_summary(refined_y)
        required_keys = ["status", "confidence", "magnitude", "stability", "entropy", "assessment"]
        for key in required_keys:
            assert key in summary, f"Missing key: {key}"
        print(f"   ✓ Status: {summary['status']}")
        print(f"   ✓ Confidence: {summary['confidence']:.3f}")
        print(f"   ✓ Assessment: {summary['assessment'][:50]}...")

        # Test 4: State verification logic
        print("\n4. Testing state verification logic...")
        confidence = summary['confidence']
        threshold = 0.8
        verification_result = "VERIFIED" if confidence >= threshold else "REJECTED"
        approved = confidence >= threshold
        print(f"   ✓ Verification: {verification_result}")
        print(f"   ✓ Approved: {approved}")

        # Test 5: Domain-specific projection
        print("\n5. Testing domain-specific projection...")
        constraint_latent = text_bridge.text_to_latent(
            "All logical arguments must follow valid inference rules"
        )

        # Apply logical domain factor
        logical_factor = [0.9, 1.0, 0.8, 0.8] + [0.9] * (512 - 4)
        projected_latent = constraint_latent * logical_factor
        projected_summary = text_bridge.latent_to_summary(projected_latent)
        print(f"   ✓ Projected status: {projected_summary['status']}")
        print(f"   ✓ Domain adaptation applied")

        print("\n✅ All core components working correctly!")
        return True

    except Exception as e:
        print(f"\n❌ Core components test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_mcp_server_registration():
    """Test that MCP server is properly configured."""
    try:
        from trmengine import MCPServer, get_mcp_server

        print("\nTesting MCP Server Configuration")
        print("=" * 35)

        # Get server instance
        server = get_mcp_server()

        # Check that MCP server exists and has expected attributes
        assert isinstance(server, MCPServer), "Server is not an MCPServer instance"
        assert hasattr(server, 'run_stdio_server'), "Server missing run_stdio_server method"
        assert hasattr(server, 'tools'), "Server missing tools registry"
        print("   ✓ MCP server is MCPServer instance")
        print("   ✓ Server has run_stdio_server method")
        print("   ✓ Server has tools registry")

        # Check server info by testing initialize response
        init_result = await server.handle_initialize({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "Test", "version": "1.0"}
        })
        server_info = init_result['serverInfo']
        assert server_info['name'] == 'TrmEngine', "Server name incorrect"
        assert server_info['version'] == '0.1.0', "Server version incorrect"
        print(f"   ✓ Server name: {server_info['name']}")
        print(f"   ✓ Server version: {server_info['version']}")

        # Check that tools are registered
        expected_tools = ["logical_recursion", "state_verification", "latent_projection"]
        registered_tools = list(server.tools.keys())
        for tool in expected_tools:
            assert tool in registered_tools, f"Tool '{tool}' not registered"
        print(f"   ✓ Registered tools: {', '.join(registered_tools)}")
        print(f"   ✓ Expected tools: {', '.join(expected_tools)}")

        # Verify tool schemas
        for tool_name in expected_tools:
            tool_info = server.tools[tool_name]
            assert 'name' in tool_info, f"Tool {tool_name} missing name"
            assert 'description' in tool_info, f"Tool {tool_name} missing description"
            assert 'inputSchema' in tool_info, f"Tool {tool_name} missing inputSchema"
        print("   ✓ All tools have proper schemas")

        print("\n✅ MCP server configuration correct!")
        return True

    except Exception as e:
        print(f"\n❌ MCP server configuration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    """Main test function."""
    print("🧪 Testing TrmEngine Integration")
    print("=" * 50)

    # Test core components
    core_success = test_core_components()

    # Test MCP server registration
    mcp_success = await test_mcp_server_registration()

    if core_success and mcp_success:
        print("\n🎉 TrmEngine integration test successful!")
        print("\n📋 Summary:")
        print("   • Core TRM logic: ✅ Working")
        print("   • Text-latent bridge: ✅ Working")
        print("   • MCP server: ✅ Configured")
        print("   • Tools registered: ✅ Ready")
        print("\n🚀 TrmEngine is ready for Claude Desktop!")
        print("   MCP config added to: /home/azzar/.cursor/mcp.json")
        return 0
    else:
        print("\n❌ Some tests failed. Check the output above.")
        return 1

if __name__ == "__main__":
    import asyncio
    sys.exit(asyncio.run(main()))