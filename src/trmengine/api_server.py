#!/usr/bin/env python3
"""
TrmEngine REST API Server

HTTP API server for TrmEngine that can be called by any LLM or application.
Provides REST endpoints for all TrmEngine functionality.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
import uvicorn
import asyncio
from .standalone_client import get_trm_client
import os


# Pydantic models for API requests
class LogicalRecursionRequest(BaseModel):
    thought: str = Field(..., description="The logical thought to refine")
    context: Optional[str] = Field(None, description="Optional context information")
    recursion_depth: Optional[int] = Field(None, description="Override recursion depth (default: 16)")

class StateVerificationRequest(BaseModel):
    proposed_action: str = Field(..., description="Action to verify")
    trm_refined_state: Dict[str, Any] = Field(..., description="Previous refinement result from logical_recursion")
    threshold: float = Field(0.85, description="Confidence threshold (0.0-1.0)")

class LatentProjectionRequest(BaseModel):
    constraints: str = Field(..., description="Logical constraints in natural language")
    target_domain: Optional[str] = Field(None, description="Domain context: mathematical, logical, causal")
    projection_strength: float = Field(0.8, description="Constraint application strength (0.0-1.0)")


# FastAPI app
app = FastAPI(
    title="TrmEngine API",
    description="The Recursive Reasoning Engine - High-precision logic offloading server",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global client instance
client = get_trm_client()


@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "name": "TrmEngine API",
        "description": "The Recursive Reasoning Engine",
        "version": "0.1.0",
        "endpoints": {
            "POST /logical-recursion": "Primary reasoning validation",
            "POST /state-verification": "Action verification gatekeeper",
            "POST /latent-projection": "Constraint projection",
            "GET /health": "Health check"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": os.path.exists(os.getenv("TRM_MODEL_PATH", "/opt/models/trm_v1.onnx")),
        "recursion_limit": int(os.getenv("RECURSION_LIMIT", "16")),
        "embedding_dim": int(os.getenv("EMBEDDING_DIM", "512"))
    }


@app.post("/logical-recursion")
async def logical_recursion_endpoint(request: LogicalRecursionRequest):
    """
    Primary thinking loop for recursive logical refinement.

    Accepts a logic seed and runs TRM core for recursive validation.
    """
    try:
        result = await client.logical_recursion(
            thought=request.thought,
            context=request.context,
            recursion_depth=request.recursion_depth
        )

        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Logical recursion failed: {str(e)}")


@app.post("/state-verification")
async def state_verification_endpoint(request: StateVerificationRequest):
    """
    Gatekeeper tool that validates proposed actions against TRM-refined states.

    Compares actions against previously validated reasoning states.
    """
    try:
        result = await client.state_verification(
            proposed_action=request.proposed_action,
            trm_refined_state=request.trm_refined_state,
            threshold=request.threshold
        )

        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"State verification failed: {str(e)}")


@app.post("/latent-projection")
async def latent_projection_endpoint(request: LatentProjectionRequest):
    """
    Bridges natural language constraints to TRM's vector space.

    Handles embedding of constraints into initial latent tensor.
    """
    try:
        result = await client.latent_projection(
            constraints=request.constraints,
            target_domain=request.target_domain,
            projection_strength=request.projection_strength
        )

        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Latent projection failed: {str(e)}")


async def demo_workflow():
    """Demo workflow showing how to use the API."""
    print("🚀 TrmEngine API Demo Workflow")
    print("=" * 40)

    # Example 1: Logical reasoning
    print("\n1. Testing logical recursion...")
    logic_request = LogicalRecursionRequest(
        thought="If all humans are mortal and Socrates is human, then Socrates is mortal",
        context="Basic syllogistic reasoning"
    )
    result1 = await client.logical_recursion(**logic_request.model_dump())
    print(f"   Status: {result1['refined_state']['status']}")
    print(f"   Confidence: {result1['refined_state']['confidence']:.3f}")

    # Example 2: Action verification
    print("\n2. Testing state verification...")
    verify_request = StateVerificationRequest(
        proposed_action="Conclude that Socrates is mortal",
        trm_refined_state=result1,
        threshold=0.8
    )
    result2 = await client.state_verification(**verify_request.model_dump())
    print(f"   Verification: {result2['verification_result']}")
    print(f"   Approved: {result2['approved']}")

    # Example 3: Constraint projection
    print("\n3. Testing latent projection...")
    projection_request = LatentProjectionRequest(
        constraints="All mathematical proofs require logical consistency",
        target_domain="mathematical",
        projection_strength=0.9
    )
    result3 = await client.latent_projection(**projection_request.model_dump())
    print(f"   Status: {result3['refined_state']['status']}")
    print(f"   Domain: {result3['target_domain']}")

    print("\n✅ API workflow demo completed!")
    print("\n📡 API Endpoints:")
    print("   POST http://localhost:8000/logical-recursion")
    print("   POST http://localhost:8000/state-verification")
    print("   POST http://localhost:8000/latent-projection")
    print("   GET  http://localhost:8000/health")


def main():
    """Run the API server."""
    import argparse

    parser = argparse.ArgumentParser(description="TrmEngine API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--demo", action="store_true", help="Run demo instead of server")

    args = parser.parse_args()

    if args.demo:
        # Run demo workflow
        asyncio.run(demo_workflow())
    else:
        # Start API server
        print(f"🚀 Starting TrmEngine API Server on {args.host}:{args.port}")
        print("📚 API Documentation: http://localhost:8000/docs")
        print("🏥 Health Check: http://localhost:8000/health")
        uvicorn.run(
            "trmengine.api_server:app",
            host=args.host,
            port=args.port,
            reload=False
        )


if __name__ == "__main__":
    main()