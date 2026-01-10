#!/usr/bin/env python3
"""
TrmEngine LLM Integration Example

Shows how any LLM can integrate with TrmEngine using HTTP API calls.
This example demonstrates integration patterns for different LLM platforms.
"""

import asyncio
import requests
import json
from typing import Dict, Any, Optional


class TrmEngineLLMClient:
    """
    Client for integrating TrmEngine with any LLM via HTTP API.
    """

    def __init__(self, api_url: str = "http://localhost:8000"):
        """
        Initialize TrmEngine client.

        Args:
            api_url: Base URL of TrmEngine API server
        """
        self.api_url = api_url.rstrip("/")
        self.session = requests.Session()

    def logical_recursion(self, thought: str, context: Optional[str] = None, recursion_depth: Optional[int] = None) -> Dict[str, Any]:
        """
        Validate logical reasoning using TrmEngine.

        Args:
            thought: The reasoning step to validate
            context: Optional context
            recursion_depth: Override recursion depth

        Returns:
            Validation result with confidence metrics
        """
        payload = {
            "thought": thought,
            "context": context
        }
        if recursion_depth:
            payload["recursion_depth"] = recursion_depth

        response = self.session.post(f"{self.api_url}/logical-recursion", json=payload)
        response.raise_for_status()
        return response.json()

    def state_verification(self, proposed_action: str, trm_refined_state: Dict[str, Any], threshold: float = 0.85) -> Dict[str, Any]:
        """
        Verify proposed actions against validated reasoning.

        Args:
            proposed_action: Action to verify
            trm_refined_state: Previous validation result
            threshold: Confidence threshold

        Returns:
            Verification result
        """
        payload = {
            "proposed_action": proposed_action,
            "trm_refined_state": trm_refined_state,
            "threshold": threshold
        }

        response = self.session.post(f"{self.api_url}/state-verification", json=payload)
        response.raise_for_status()
        return response.json()

    def latent_projection(self, constraints: str, target_domain: Optional[str] = None, projection_strength: float = 0.8) -> Dict[str, Any]:
        """
        Project logical constraints into reasoning space.

        Args:
            constraints: Logical constraints
            target_domain: Domain context
            projection_strength: Projection strength

        Returns:
            Projection result
        """
        payload = {
            "constraints": constraints,
            "target_domain": target_domain,
            "projection_strength": projection_strength
        }

        response = self.session.post(f"{self.api_url}/latent-projection", json=payload)
        response.raise_for_status()
        return response.json()

    def health_check(self) -> Dict[str, Any]:
        """Check TrmEngine API health."""
        response = self.session.get(f"{self.api_url}/health")
        response.raise_for_status()
        return response.json()


async def grok_integration_example():
    """
    Example showing how Grok (or any LLM) can integrate with TrmEngine.

    This demonstrates the hybrid reasoning workflow where the LLM does
    planning and synthesis, while TrmEngine handles logical validation.
    """
    print("🤖 Grok + TrmEngine Integration Example")
    print("=" * 50)

    # Initialize TrmEngine client
    trm_client = TrmEngineLLMClient()

    # Simulate Grok's reasoning process with TrmEngine validation
    print("\n🎯 Reasoning Problem: Validate syllogistic logic")
    print("   Premise 1: All humans are mortal")
    print("   Premise 2: Socrates is human")
    print("   Conclusion: Socrates is mortal")

    # Step 1: Grok proposes reasoning (planning phase)
    proposed_thought = "If all humans are mortal and Socrates is human, then Socrates is mortal"
    print(f"\n🧠 Grok proposes: '{proposed_thought}'")

    # Step 2: Offload to TrmEngine for validation (verification phase)
    print("\n⚡ Offloading to TrmEngine for logical validation...")
    validation_result = trm_client.logical_recursion(
        thought=proposed_thought,
        context="Basic syllogistic reasoning"
    )

    print(f"   Status: {validation_result['refined_state']['status']}")
    print(f"   Confidence: {validation_result['refined_state']['confidence']:.3f}")
    print(f"   Assessment: {validation_result['assessment']}")

    # Step 3: Grok makes decision based on TrmEngine validation
    confidence = validation_result['refined_state']['confidence']
    if confidence > 0.8:
        print("\n✅ Grok accepts: High confidence validation")
        print("   Proceeding with conclusion...")

        # Step 4: Verify specific action
        action = "Conclude that Socrates is mortal"
        verification = trm_client.state_verification(action, validation_result)

        if verification['approved']:
            print(f"   Action '{action}' VERIFIED")
            print("   ✅ Final conclusion accepted")
        else:
            print(f"   Action '{action}' REJECTED")
            print("   🔄 Revising approach...")

    else:
        print("\n⚠️  Grok requests revision: Low confidence validation")
        print("   🔄 Refining reasoning approach...")

    print("\n🎉 Hybrid reasoning workflow completed!")


async def multi_llm_integration_example():
    """
    Example showing how multiple LLMs could share TrmEngine validation.
    """
    print("\n🌐 Multi-LLM Integration Example")
    print("=" * 40)

    trm_client = TrmEngineLLMClient()

    # Different LLMs proposing different reasoning approaches
    llms_and_reasoning = [
        ("Claude", "Using formal logic: ∀x(Human(x) → Mortal(x)) ∧ Human(Socrates) ⊨ Mortal(Socrates)"),
        ("GPT", "Step-by-step: Humans die, Socrates is human, therefore Socrates dies"),
        ("Grok", "Socratic method: Question assumptions about mortality and humanity")
    ]

    results = []
    for llm_name, reasoning in llms_and_reasoning:
        print(f"\n🤖 {llm_name} proposes: {reasoning[:60]}...")

        # All LLMs use same TrmEngine validation
        validation = trm_client.logical_recursion(
            thought=reasoning,
            context=f"{llm_name}'s logical reasoning approach"
        )

        confidence = validation['refined_state']['confidence']
        status = validation['refined_state']['status']

        print(f"   TrmEngine validation: {status} ({confidence:.3f})")
        results.append((llm_name, confidence, status))

    # Compare results
    print("
📊 Validation Results:"    for llm_name, confidence, status in results:
        print(".3f")

    # Find best validated reasoning
    best_llm = max(results, key=lambda x: x[1])
    print(f"\n🏆 Best validated reasoning: {best_llm[0]} ({best_llm[1]:.3f} confidence)")


async def constraint_driven_reasoning_example():
    """
    Example of constraint-driven reasoning using latent projection.
    """
    print("\n🎯 Constraint-Driven Reasoning Example")
    print("=" * 45)

    trm_client = TrmEngineLLMClient()

    # Define domain constraints
    constraints = "All mathematical proofs must be logically consistent and follow deductive rules"
    domain = "mathematical"

    print(f"🔒 Applying constraints: {constraints[:50]}...")
    print(f"🎯 Target domain: {domain}")

    # Project constraints into reasoning space
    projection = trm_client.latent_projection(
        constraints=constraints,
        target_domain=domain,
        projection_strength=0.9
    )

    print(f"\n📈 Projection result:")
    print(f"   Status: {projection['refined_state']['status']}")
    print(f"   Confidence: {projection['refined_state']['confidence']:.3f}")
    print(f"   Proven Path: {projection['proven_path'][:80]}...")

    # Use projected constraints to validate a proof
    proof_to_validate = "Theorem: The sum of angles in a triangle equals 180°. Proof: Draw auxiliary lines and use properties of parallel lines."

    print(f"\n📐 Validating mathematical proof...")
    proof_validation = trm_client.logical_recursion(
        thought=proof_to_validate,
        context=f"Mathematical proof under {domain} constraints"
    )

    print(f"   Proof validation: {proof_validation['refined_state']['status']}")
    print(f"   Proof confidence: {proof_validation['refined_state']['confidence']:.3f}")

    print("\n✅ Constraint-driven reasoning completed!")


def main():
    """Main function to run integration examples."""
    import argparse

    parser = argparse.ArgumentParser(description="TrmEngine LLM Integration Examples")
    parser.add_argument("--api-url", default="http://localhost:8000",
                       help="TrmEngine API server URL")
    parser.add_argument("--example", choices=["grok", "multi", "constraint", "all"],
                       default="all", help="Which example to run")

    args = parser.parse_args()

    # Check if TrmEngine API is running
    try:
        client = TrmEngineLLMClient(args.api_url)
        health = client.health_check()
        print(f"✅ TrmEngine API connected: {health}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Cannot connect to TrmEngine API at {args.api_url}")
        print("   Make sure the API server is running:")
        print("   cd TrmEngine && uv run python -m trmengine.api_server")
        return 1

    # Run selected example(s)
    if args.example in ["grok", "all"]:
        asyncio.run(grok_integration_example())

    if args.example in ["multi", "all"]:
        asyncio.run(multi_llm_integration_example())

    if args.example in ["constraint", "all"]:
        asyncio.run(constraint_driven_reasoning_example())

    print("\n🚀 Integration examples completed!")
    print("\n💡 Key Integration Points:")
    print("   • Any LLM can call TrmEngine via HTTP API")
    print("   • Supports hybrid reasoning: LLM plans, TrmEngine validates")
    print("   • Enables consistent logic validation across different LLMs")
    print("   • Works with Claude Desktop (MCP), or standalone HTTP API")

    return 0


if __name__ == "__main__":
    exit(main())