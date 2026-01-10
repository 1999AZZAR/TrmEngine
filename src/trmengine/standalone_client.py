#!/usr/bin/env python3
"""
TrmEngine Standalone Client

Direct API access to TrmEngine for use with any LLM or application.
Bypasses MCP protocol for universal compatibility.
"""

import asyncio
import json
from typing import Dict, Any, Optional
from .core import TRMLogicCore, TextLatentBridge
import os


class TrmEngineClient:
    """
    Standalone client for TrmEngine that can be used by any LLM or application.
    Provides direct API access without MCP protocol dependencies.
    """

    def __init__(self, model_path: Optional[str] = None, recursion_limit: int = 16):
        """Initialize TrmEngine client."""
        self.trm_core = TRMLogicCore(
            model_path=model_path,
            recursion_depth=recursion_limit
        )
        self.text_bridge = TextLatentBridge()

    async def logical_recursion(self, thought: str, context: Optional[str] = None, recursion_depth: Optional[int] = None) -> Dict[str, Any]:
        """
        Primary thinking loop for recursive logical refinement.

        Args:
            thought: The logical thought to refine
            context: Optional context
            recursion_depth: Override recursion depth

        Returns:
            Refined logic state with confidence metrics
        """
        try:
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
            return {
                "error": f"Logical recursion failed: {str(e)}",
                "original_thought": thought,
                "status": "ERROR"
            }

    async def state_verification(self, proposed_action: str, trm_refined_state: Dict[str, Any], threshold: float = 0.85) -> Dict[str, Any]:
        """
        Gatekeeper tool for action verification.

        Args:
            proposed_action: Action to verify
            trm_refined_state: Previous refinement result
            threshold: Confidence threshold

        Returns:
            Verification result
        """
        try:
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
                "confidence_score": trm_confidence,
                "threshold_used": threshold,
                "message": message,
                "trm_state_summary": {
                    "status": trm_refined_state.get("refined_state", {}).get("status"),
                    "original_assessment": trm_refined_state.get("assessment")
                }
            }

        except Exception as e:
            return {
                "error": f"State verification failed: {str(e)}",
                "proposed_action": proposed_action,
                "verification_result": "ERROR",
                "approved": False
            }

    async def latent_projection(self, constraints: str, target_domain: Optional[str] = None, projection_strength: float = 0.8) -> Dict[str, Any]:
        """
        Constraint projection into latent space.

        Args:
            constraints: Logical constraints
            target_domain: Domain context
            projection_strength: Projection strength

        Returns:
            Projected constraints result
        """
        try:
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
                "projection_strength": projection_strength,
                "projected_latent": {
                    "shape": refined_y.shape,
                    "magnitude": summary["magnitude"],
                    "stability": summary["stability"]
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
            return {
                "error": f"Latent projection failed: {str(e)}",
                "constraints": constraints,
                "status": "ERROR"
            }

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


# Global client instance for easy access
_default_client = None

def get_trm_client() -> TrmEngineClient:
    """Get or create default TrmEngine client."""
    global _default_client
    if _default_client is None:
        _default_client = TrmEngineClient(
            model_path=os.getenv("TRM_MODEL_PATH"),
            recursion_limit=int(os.getenv("RECURSION_LIMIT", "16"))
        )
    return _default_client


async def demo():
    """Demo of standalone TrmEngine usage."""
    client = get_trm_client()

    print("🎯 TrmEngine Standalone Demo")
    print("=" * 40)

    # Test logical recursion
    print("\n1. Testing logical recursion...")
    result1 = await client.logical_recursion(
        "If all humans are mortal and Socrates is human, then Socrates is mortal",
        "Basic syllogistic reasoning"
    )
    print(f"   Status: {result1['refined_state']['status']}")
    print(f"   Confidence: {result1['refined_state']['confidence']:.3f}")

    # Test state verification
    print("\n2. Testing state verification...")
    result2 = await client.state_verification(
        "Conclude that Socrates is mortal",
        result1
    )
    print(f"   Verification: {result2['verification_result']}")
    print(f"   Approved: {result2['approved']}")

    # Test latent projection
    print("\n3. Testing latent projection...")
    result3 = await client.latent_projection(
        "All logical arguments must follow valid inference rules",
        "logical"
    )
    print(f"   Status: {result3['refined_state']['status']}")
    print(f"   Proven Path: {result3['proven_path'][:60]}...")

    print("\n✅ Standalone TrmEngine ready for any LLM integration!")


if __name__ == "__main__":
    asyncio.run(demo())