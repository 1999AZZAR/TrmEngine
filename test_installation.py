#!/usr/bin/env python3
"""
TrmEngine Installation Test

Quick verification that TrmEngine is properly installed and functional.
"""

import sys
import os

# Add src to path for testing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all modules can be imported."""
    try:
        from trmengine.core import TRMLogicCore, TextLatentBridge
        from trmengine import MCPServer, get_mcp_server
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def test_core_functionality():
    """Test basic core functionality."""
    try:
        from trmengine.core import TRMLogicCore, TextLatentBridge
        import numpy as np

        # Test TRM Core
        trm = TRMLogicCore()
        bridge = TextLatentBridge()

        # Test text to latent
        latent = bridge.text_to_latent("Test thought")
        assert latent.shape == (512,), f"Expected shape (512,), got {latent.shape}"

        # Test refinement
        initial_y = np.zeros(512)
        refined_y, convergence_score, logical_quality = trm.refine_thought(latent, initial_y)
        assert refined_y.shape == (512,), f"Expected shape (512,), got {refined_y.shape}"
        assert 0.0 <= convergence_score <= 1.0, f"Convergence score {convergence_score} out of range [0,1]"
        assert 0.0 <= logical_quality <= 1.0, f"Logical quality {logical_quality} out of range [0,1]"

        # Test summary
        summary = bridge.latent_to_summary(refined_y)
        required_keys = ["status", "confidence", "magnitude", "stability", "entropy", "assessment"]
        for key in required_keys:
            assert key in summary, f"Missing key: {key}"

        print("✓ Core functionality tests passed")
        return True

    except Exception as e:
        print(f"✗ Core functionality test failed: {e}")
        return False

def test_mcp_tools():
    """Test MCP server setup."""
    try:
        from trmengine import MCPServer, get_mcp_server

        # Get server instance and check that MCP server is properly configured
        server = get_mcp_server()
        assert isinstance(server, MCPServer), "Server is not an MCPServer instance"
        assert hasattr(server, 'tools'), "Server missing tools registry"
        assert hasattr(server, 'run_stdio_server'), "Server missing run_stdio_server method"

        # Check that tools are registered
        expected_tools = ['logical_recursion', 'state_verification', 'latent_projection']
        registered_tools = list(server.tools.keys())
        for tool in expected_tools:
            assert tool in registered_tools, f"Tool '{tool}' not registered"

        assert len(server.tools) == 3, f"Expected 3 tools, got {len(server.tools)}"

        print("✓ MCP server setup tests passed")
        return True

    except Exception as e:
        print(f"✗ MCP tools test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing TrmEngine Installation")
    print("=" * 40)

    tests = [
        test_imports,
        test_core_functionality,
        test_mcp_tools
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1
        print()

    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 TrmEngine installation successful!")
        print("\nNext steps:")
        print("1. Configure your MCP client (see README.md)")
        print("2. Optionally train/download a TRM model")
        print("3. Start using the reasoning tools!")
        return 0
    else:
        print("❌ Some tests failed. Check the output above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())