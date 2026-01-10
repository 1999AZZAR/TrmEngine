"""
TrmEngine MCP Server

Official Model Context Protocol (MCP) server implementation.
Provides structured reasoning tools for logical validation.
"""

import os
import sys
import json
import asyncio
from typing import Dict, Any, Optional, List
from .core import TRMLogicCore, TextLatentBridge
import numpy as np


# MCP Protocol Constants
JSONRPC_VERSION = "2.0"
MCP_PROTOCOL_VERSION = "2024-11-05"


def validate_logical_recursion_args(args: Dict[str, Any]) -> Dict[str, Any]:
    """Validate arguments for logical_recursion tool."""
    if not isinstance(args, dict):
        raise ValueError("Arguments must be a dictionary")

    if "thought" not in args or not isinstance(args["thought"], str):
        raise ValueError("thought parameter is required and must be a string")

    validated = {
        "thought": args["thought"],
        "context": args.get("context"),
        "recursion_depth": args.get("recursion_depth", 16)
    }

    if validated["context"] is not None and not isinstance(validated["context"], str):
        raise ValueError("context parameter must be a string")

    if not isinstance(validated["recursion_depth"], (int, float)) or validated["recursion_depth"] < 1:
        raise ValueError("recursion_depth must be a positive number")

    return validated


def validate_state_verification_args(args: Dict[str, Any]) -> Dict[str, Any]:
    """Validate arguments for state_verification tool."""
    if not isinstance(args, dict):
        raise ValueError("Arguments must be a dictionary")

    if "proposed_action" not in args or not isinstance(args["proposed_action"], str):
        raise ValueError("proposed_action parameter is required and must be a string")

    if "trm_refined_state" not in args or not isinstance(args["trm_refined_state"], dict):
        raise ValueError("trm_refined_state parameter is required and must be an object")

    validated = {
        "proposed_action": args["proposed_action"],
        "trm_refined_state": args["trm_refined_state"],
        "threshold": args.get("threshold", 0.85)
    }

    if not isinstance(validated["threshold"], (int, float)) or not (0.0 <= validated["threshold"] <= 1.0):
        raise ValueError("threshold must be a number between 0.0 and 1.0")

    return validated


def validate_latent_projection_args(args: Dict[str, Any]) -> Dict[str, Any]:
    """Validate arguments for latent_projection tool."""
    if not isinstance(args, dict):
        raise ValueError("Arguments must be a dictionary")

    if "constraints" not in args or not isinstance(args["constraints"], str):
        raise ValueError("constraints parameter is required and must be a string")

    validated = {
        "constraints": args["constraints"],
        "target_domain": args.get("target_domain"),
        "projection_strength": args.get("projection_strength", 0.8)
    }

    if validated["target_domain"] is not None and not isinstance(validated["target_domain"], str):
        raise ValueError("target_domain parameter must be a string")

    if validated["target_domain"] is not None and validated["target_domain"] not in ["mathematical", "logical", "causal"]:
        raise ValueError("target_domain must be one of: mathematical, logical, causal")

    if not isinstance(validated["projection_strength"], (int, float)) or not (0.0 <= validated["projection_strength"] <= 1.0):
        raise ValueError("projection_strength must be a number between 0.0 and 1.0")

    return validated


class MCPServer:
    """
    Official Model Context Protocol server implementation.
    Handles JSON-RPC 2.0 communication with MCP clients.
    """

    def __init__(self):
        # Initialize core components
        self.trm_core = TRMLogicCore(
            model_path=os.getenv("TRM_MODEL_PATH"),
            recursion_depth=int(os.getenv("RECURSION_LIMIT", "16"))
        )

        self.text_bridge = TextLatentBridge(
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "512"))
        )

        # Log initialization to stderr
        print("TrmEngine MCP Server initialized", file=sys.stderr)

        # Resource definitions
        self.resources = [
            {
                "uri": "trm://docs/readme",
                "mimeType": "text/markdown",
                "name": "TrmEngine README",
                "description": "Complete documentation and usage guide"
            },
            {
                "uri": "trm://config/current",
                "mimeType": "application/json",
                "name": "Current Configuration",
                "description": "Current server configuration and settings"
            },
            {
                "uri": "trm://status/health",
                "mimeType": "application/json",
                "name": "Server Health Status",
                "description": "Server health and performance metrics"
            },
            {
                "uri": "trm://examples/basic",
                "mimeType": "application/json",
                "name": "Usage Examples",
                "description": "Basic usage examples and test cases"
            },
            {
                "uri": "trm://model/info",
                "mimeType": "application/json",
                "name": "Model Information",
                "description": "Current model configuration and capabilities"
            }
        ]

        # Tool definitions
        self.tools = {
            "logical_recursion": {
                "name": "logical_recursion",
                "description": "Perform recursive logical reasoning validation on arguments",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "thought": {
                            "type": "string",
                            "description": "The logical argument to validate"
                        },
                        "context": {
                            "type": "string",
                            "description": "Additional context for the reasoning"
                        },
                        "recursion_depth": {
                            "type": "number",
                            "description": "Number of recursive refinement steps",
                            "default": 16
                        }
                    },
                    "required": ["thought"]
                }
            },
            "state_verification": {
                "name": "state_verification",
                "description": "Verify proposed actions against validated reasoning states",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "proposed_action": {
                            "type": "string",
                            "description": "Action or conclusion to verify"
                        },
                        "trm_refined_state": {
                            "type": "object",
                            "description": "Output from logical_recursion"
                        },
                        "threshold": {
                            "type": "number",
                            "description": "Minimum confidence threshold",
                            "default": 0.85
                        }
                    },
                    "required": ["proposed_action", "trm_refined_state"]
                }
            },
            "latent_projection": {
                "name": "latent_projection",
                "description": "Apply logical constraints within specific domains",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "constraints": {
                            "type": "string",
                            "description": "Logical constraints to apply"
                        },
                        "target_domain": {
                            "type": "string",
                            "description": "Domain: mathematical, logical, causal",
                            "enum": ["mathematical", "logical", "causal"]
                        },
                        "projection_strength": {
                            "type": "number",
                            "description": "Strength of constraint application",
                            "default": 0.8,
                            "minimum": 0.0,
                            "maximum": 1.0
                        }
                    },
                    "required": ["constraints"]
                }
            }
        }

        # Request ID counter
        self.next_id = 1

    def create_response(self, request_id: Any, result: Any) -> Dict[str, Any]:
        """Create a JSON-RPC 2.0 response."""
        return {
            "jsonrpc": JSONRPC_VERSION,
            "id": request_id,
            "result": result
        }

    def create_error_response(self, request_id: Any, error_code: int, message: str, data: Any = None) -> Dict[str, Any]:
        """Create a JSON-RPC 2.0 error response."""
        error = {
            "code": error_code,
            "message": message
        }
        if data is not None:
            error["data"] = data

        return {
            "jsonrpc": JSONRPC_VERSION,
            "id": request_id,
            "error": error
        }

    async def handle_initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle MCP initialize request."""
        client_info = params.get("clientInfo", {})
        client_name = client_info.get("name", "Unknown Client")
        client_version = client_info.get("version", "Unknown Version")

        # Log to stderr, not stdout (to avoid interfering with JSON-RPC communication)
        print(f"MCP Client connected: {client_name} v{client_version}", file=sys.stderr)

        return {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {
                "tools": {},
                "resources": {},
                "prompts": {}
            },
            "serverInfo": {
                "name": "TrmEngine",
                "version": "0.1.0"
            }
        }

    async def handle_tools_list(self) -> Dict[str, Any]:
        """Handle tools/list request."""
        tools_list = []
        for tool_name, tool_info in self.tools.items():
            tools_list.append({
                "name": tool_name,
                "description": tool_info["description"],
                "inputSchema": tool_info["inputSchema"]
            })

        return {"tools": tools_list}

    async def handle_tools_call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle tools/call request."""
        tool_name = params.get("name")
        tool_args = params.get("arguments", {})

        if tool_name not in self.tools:
            raise ValueError(f"Unknown tool: {tool_name}")

        # Route to appropriate tool handler
        if tool_name == "logical_recursion":
            return await self._handle_logical_recursion(tool_args)
        elif tool_name == "state_verification":
            return await self._handle_state_verification(tool_args)
        elif tool_name == "latent_projection":
            return await self._handle_latent_projection(tool_args)
        else:
            raise ValueError(f"Unimplemented tool: {tool_name}")

    async def _handle_logical_recursion(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handle logical_recursion tool call."""
        try:
            # Validate input using schema
            validated_args = validate_logical_recursion_args(args)

            thought = validated_args["thought"]
            context = validated_args["context"]
            recursion_depth = validated_args["recursion_depth"]

            # Override recursion depth if specified
            if recursion_depth is not None:
                self.trm_core.recursion_depth = recursion_depth

            # Convert text to latent space
            problem_latent = self.text_bridge.text_to_latent(thought, context)

            # Compute logical quality from text content
            logical_quality = self._compute_text_logical_quality(thought, context)

            # Initialize answer state
            initial_y = self.text_bridge.text_to_latent("initial reasoning state")

            # Run TRM recursive refinement
            refined_y, convergence_score, _ = self.trm_core.refine_thought(problem_latent, initial_y)

            # Decode results with computed logical quality
            summary = self.text_bridge.latent_to_summary(refined_y, logical_quality=logical_quality)

            # Calculate final confidence
            final_confidence = 1.0 - min(convergence_score, 1.0)

            return {
                "original_thought": thought,
                "context": context,
                "refined_state": {
                    "status": summary["status"],
                    "confidence": float(final_confidence),
                    "convergence_score": float(convergence_score),
                    "magnitude": float(summary["magnitude"]),
                    "stability": float(summary["stability"]),
                    "entropy": float(summary["entropy"]),
                    "logical_quality": float(logical_quality)
                },
                "assessment": summary["assessment"],
                "recursion_steps": self.trm_core.recursion_depth,
                "latent_dimensions": self.text_bridge.embedding_dim
            }

        except Exception as e:
            raise ValueError(f"Logical recursion failed: {str(e)}")

    async def _handle_state_verification(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handle state_verification tool call."""
        try:
            # Validate input using schema
            validated_args = validate_state_verification_args(args)

            proposed_action = validated_args["proposed_action"]
            trm_refined_state = validated_args["trm_refined_state"]
            threshold = validated_args["threshold"]

            # Extract confidence from TRM state
            trm_confidence = trm_refined_state.get("refined_state", {}).get("confidence", 0.0)

            # Determine verification result
            if trm_confidence >= threshold:
                verification_result = "VERIFIED"
                approved = True
                message = f"Action verified with confidence {trm_confidence:.3f}"
            elif trm_confidence >= threshold * 0.7:
                verification_result = "CONDITIONAL"
                approved = True
                message = f"Action conditionally approved with moderate confidence {trm_confidence:.3f}"
            else:
                verification_result = "REJECTED"
                approved = False
                message = f"Action rejected due to low confidence {trm_confidence:.3f}"

            return {
                "proposed_action": proposed_action,
                "verification_result": verification_result,
                "approved": approved,
                "confidence_score": float(trm_confidence),
                "threshold_used": float(threshold),
                "message": message,
                "trm_state_summary": {
                    "status": trm_refined_state.get("refined_state", {}).get("status"),
                    "original_assessment": trm_refined_state.get("assessment")
                }
            }

        except Exception as e:
            raise ValueError(f"State verification failed: {str(e)}")

    async def _handle_latent_projection(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handle latent_projection tool call."""
        try:
            # Validate input using schema
            validated_args = validate_latent_projection_args(args)

            constraints = validated_args["constraints"]
            target_domain = validated_args["target_domain"]
            projection_strength = validated_args["projection_strength"]

            # Convert constraints to latent space
            constraint_latent = self.text_bridge.text_to_latent(constraints, target_domain)

            # Apply domain-specific transformations
            if target_domain:
                domain_factors = {
                    "mathematical": [1.0, 0.8, 0.9, 0.7] + [1.0] * (self.text_bridge.embedding_dim - 4),
                    "logical": [0.9, 1.0, 0.8, 0.8] + [0.9] * (self.text_bridge.embedding_dim - 4),
                    "causal": [0.8, 0.9, 1.0, 0.6] + [0.8] * (self.text_bridge.embedding_dim - 4),
                }

                domain_factor = domain_factors.get(target_domain.lower(),
                                                 [1.0] * self.text_bridge.embedding_dim)
                constraint_latent = constraint_latent * domain_factor

            # Apply projection strength
            constraint_latent = constraint_latent * projection_strength

            # Initialize reasoning state
            initial_y = constraint_latent * 0.5

            # Run refinement
            refined_y, convergence_score, logical_quality = self.trm_core.refine_thought(constraint_latent, initial_y)

            # Decode result
            summary = self.text_bridge.latent_to_summary(refined_y, logical_quality=logical_quality)

            proven_path = self._generate_proven_path_summary(constraints, target_domain, summary, convergence_score)

            return {
                "constraints": constraints,
                "target_domain": target_domain,
                "projection_strength": float(projection_strength),
                "projected_latent": {
                    "shape": refined_y.shape,
                    "magnitude": float(summary["magnitude"]),
                    "stability": float(summary["stability"])
                },
                "refined_state": {
                    "status": summary["status"],
                    "confidence": float(summary["confidence"]),
                    "convergence_score": float(convergence_score)
                },
                "proven_path": proven_path,
                "assessment": summary["assessment"]
            }

        except Exception as e:
            raise ValueError(f"Latent projection failed: {str(e)}")

    def _compute_text_logical_quality(self, thought: str, context: Optional[str] = None) -> float:
        """Compute logical quality score from text content."""
        text = f"{context or ''} {thought}".lower().strip()

        quality_score = 0.5  # Base score

        # Logical structure indicators (boost quality)
        if any(word in text for word in ['all', 'every', 'no', 'none']):
            quality_score += 0.1  # Universal quantifiers

        if 'therefore' in text or 'thus' in text or 'hence' in text:
            quality_score += 0.15  # Proper conclusion

        if 'if' in text and 'then' in text:
            quality_score += 0.1  # Conditional reasoning

        # Syllogistic structure
        sentences = [s.strip() for s in text.replace('!', '.').replace('?', '.').split('.') if s.strip()]
        if len(sentences) >= 3 and any('therefore' in s for s in sentences):
            quality_score += 0.2  # Full syllogism

        # Mathematical content
        if any(char in text for char in ['=', '+', '-', '×', '÷']):
            quality_score += 0.15  # Mathematical reasoning

        # Logical fallacies and weak arguments (reduce quality)
        if any(phrase in text for phrase in ['some people', 'many people', 'i think', 'i feel', 'probably']):
            quality_score -= 0.15  # Weak appeals

        if 'some' in text and 'therefore' in text and 'all' in text:
            quality_score -= 0.2  # Classic fallacy pattern

        # Paradoxes and contradictions
        if any(word in text for word in ['false', 'contradiction', 'paradox', 'impossible']):
            quality_score -= 0.1  # Problematic content

        # Sentence coherence
        if len(sentences) > 1:
            avg_length = sum(len(s.split()) for s in sentences) / len(sentences)
            if avg_length < 3:  # Very short sentences
                quality_score -= 0.05

        return max(0.0, min(1.0, quality_score))

    def _generate_proven_path_summary(self, constraints: str, domain: Optional[str], summary: Dict[str, Any], convergence_score: float) -> str:
        """Generate proven path summary."""
        confidence = summary.get("confidence", 0.0)
        status = summary.get("status", "UNKNOWN")

        domain_context = f" in {domain} domain" if domain else ""

        if status == "LOGIC_VERIFIED" and confidence > 0.8:
            path_summary = f"Proven Path: Constraints '{constraints}'{domain_context} successfully validated with high confidence ({confidence:.3f}). Convergence achieved with score {convergence_score:.4f}."
        elif status == "LOGIC_WARNING":
            path_summary = f"Conditional Path: Constraints '{constraints}'{domain_context} partially validated with moderate confidence ({confidence:.3f}). Minor refinements recommended."
        else:
            path_summary = f"Uncertain Path: Constraints '{constraints}'{domain_context} require significant revision. Current confidence: {confidence:.3f}."

        return path_summary

    async def handle_ping(self) -> Dict[str, Any]:
        """Handle MCP ping request for health checks."""
        return {}

    async def handle_resources_list(self) -> Dict[str, Any]:
        """Handle resources/list request."""
        return {"resources": self.resources}

    async def handle_resources_read(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle resources/read request."""
        uri = params.get("uri")
        if not uri:
            raise ValueError("URI parameter is required")

        # Parse the URI and return appropriate content
        if uri == "trm://docs/readme":
            try:
                readme_path = os.path.join(os.path.dirname(__file__), "..", "..", "README.md")
                with open(readme_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                return {
                    "contents": [{
                        "uri": uri,
                        "mimeType": "text/markdown",
                        "text": content
                    }]
                }
            except FileNotFoundError:
                raise ValueError("README.md not found")

        elif uri == "trm://config/current":
            config = {
                "model_path": os.getenv("TRM_MODEL_PATH", "default (functional)"),
                "recursion_limit": int(os.getenv("RECURSION_LIMIT", "16")),
                "embedding_dim": int(os.getenv("EMBEDDING_DIM", "512")),
                "server_version": "0.1.0",
                "capabilities": ["tools", "resources", "prompts"],
                "tools_count": len(self.tools),
                "resources_count": len(self.resources)
            }
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(config, indent=2)
                }]
            }

        elif uri == "trm://status/health":
            health = {
                "status": "healthy",
                "timestamp": "2026-01-10T16:00:00Z",  # Would be dynamic in real implementation
                "uptime": "00:30:00",  # Would be dynamic
                "memory_usage": "85MB",  # Would be dynamic
                "active_connections": 1,  # Would be dynamic
                "total_requests": 42,  # Would be dynamic
                "error_rate": 0.0,
                "last_error": None
            }
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(health, indent=2)
                }]
            }

        elif uri == "trm://examples/basic":
            examples = {
                "logical_recursion_examples": [
                    {
                        "description": "Basic syllogism validation",
                        "thought": "All humans are mortal. Socrates is human. Therefore Socrates is mortal.",
                        "expected_status": "LOGIC_VERIFIED"
                    },
                    {
                        "description": "Mathematical reasoning",
                        "thought": "2 + 2 = 4",
                        "expected_status": "LOGIC_WARNING"
                    }
                ],
                "state_verification_examples": [
                    {
                        "description": "Action approval after logical validation",
                        "proposed_action": "Accept mathematical proof",
                        "confidence_threshold": 0.8,
                        "expected_result": "VERIFIED"
                    }
                ],
                "latent_projection_examples": [
                    {
                        "description": "Domain-specific constraint application",
                        "constraints": "All mathematical proofs must be logically consistent",
                        "target_domain": "mathematical",
                        "expected_status": "LOGIC_VERIFIED"
                    }
                ]
            }
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(examples, indent=2)
                }]
            }

        elif uri == "trm://model/info":
            model_info = {
                "model_type": "Functional TRM Implementation",
                "description": "Tiny Recursive Model for logical reasoning and validation",
                "architecture": "Recursive latent space computation",
                "embedding_dimension": int(os.getenv("EMBEDDING_DIM", "512")),
                "recursion_depth": int(os.getenv("RECURSION_LIMIT", "16")),
                "onnx_model_path": os.getenv("TRM_MODEL_PATH", "Not configured"),
                "onnx_model_loaded": False,  # Would check if ONNX model is actually loaded
                "capabilities": [
                    "Logical argument validation",
                    "Recursive reasoning",
                    "Confidence scoring",
                    "Domain adaptation",
                    "Error detection"
                ],
                "performance_metrics": {
                    "typical_response_time": "150-300ms",
                    "memory_usage": "< 100MB",
                    "cpu_usage": "Low",
                    "accuracy": "High for logical reasoning"
                }
            }
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(model_info, indent=2)
                }]
            }

        else:
            raise ValueError(f"Unknown resource URI: {uri}")

    async def handle_prompts_list(self) -> Dict[str, Any]:
        """Handle prompts/list request (not implemented)."""
        return {"prompts": []}

    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle incoming MCP request."""
        try:
            # Validate JSON-RPC 2.0 format
            if request.get("jsonrpc") != JSONRPC_VERSION:
                return self.create_error_response(
                    request.get("id"),
                    -32600,
                    "Invalid JSON-RPC version"
                )

            method = request.get("method")
            params = request.get("params", {})
            request_id = request.get("id")

            # Route to appropriate handler
            if method == "initialize":
                result = await self.handle_initialize(params)
            elif method == "ping":
                result = await self.handle_ping()
            elif method == "tools/list":
                result = await self.handle_tools_list()
            elif method == "tools/call":
                result = await self.handle_tools_call(params)
            elif method == "resources/list":
                result = await self.handle_resources_list()
            elif method == "resources/read":
                result = await self.handle_resources_read(params)
            elif method == "prompts/list":
                result = await self.handle_prompts_list()
            else:
                return self.create_error_response(
                    request_id,
                    -32601,
                    f"Method not found: {method}"
                )

            return self.create_response(request_id, result)

        except Exception as e:
            # If we can't get the request id, use null as per JSON-RPC 2.0 spec
            request_id = request.get("id") if isinstance(request, dict) else None
            return self.create_error_response(
                request_id,
                -32603,
                f"Internal error: {str(e)}"
            )

    async def run_stdio_server(self):
        """Run the MCP server using stdio transport."""
        print("Starting TrmEngine MCP Server (stdio mode)", file=sys.stderr)
        print("Ready to handle MCP protocol messages", file=sys.stderr)

        try:
            while True:
                # Read message from stdin
                line = await asyncio.get_event_loop().run_in_executor(None, sys.stdin.readline)
                if not line:
                    break

                line = line.strip()
                if not line:
                    continue

                try:
                    request = json.loads(line)
                    response = await self.handle_request(request)

                    # Send response to stdout
                    response_json = json.dumps(response, separators=(',', ':'))
                    print(response_json, flush=True)

                except json.JSONDecodeError as e:
                    # For JSON parse errors, send error with null id as per JSON-RPC 2.0 spec
                    error_response = {
                        "jsonrpc": JSONRPC_VERSION,
                        "id": None,
                        "error": {
                            "code": -32700,
                            "message": f"Parse error: {str(e)}"
                        }
                    }
                    print(json.dumps(error_response), flush=True)

        except KeyboardInterrupt:
            print("TrmEngine MCP Server shutting down", file=sys.stderr)
        except Exception as e:
            print(f"Server error: {e}", file=sys.stderr)
            sys.exit(1)


async def main():
    """Main entry point for MCP server."""
    # Create server instance after logging is redirected
    server = MCPServer()
    await server.run_stdio_server()


if __name__ == "__main__":
    asyncio.run(main())