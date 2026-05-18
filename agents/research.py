import json
import time
from core.state import Hypothesis
from core.llm import get_llm, strip_markdown_fences, invoke_with_retry
from core.logging_config import get_logger

logger = get_logger(__name__)

def research_node(state: dict) -> dict:
    """Generates ranked candidate hypotheses from parsed sources."""
    plan = state["research_plan"]
    parsed_sources = state.get("parsed_sources", [])
    num_requested = plan.get("num_hypotheses_requested", 3)
    logger.info("Node | research | sources=%d requesting=%d hypotheses",
                len(parsed_sources), num_requested)
    t0 = time.time()

    llm = get_llm(temperature=0.3)

    # Build compressed context from parsed sources
    source_context = []
    for ps in parsed_sources:
        facts = "\n".join(f"- {f}" for f in ps.get("relevant_facts", []))
        source_context.append(f"--- {ps['source_type']} ---\n{facts}")

    prompt = f"""Research plan:
{json.dumps(plan, indent=2)}

Parsed data sources:
{"\n\n".join(source_context)}

Generate {num_requested} ranked candidate hypotheses as JSON."""

    with open("prompts/research.txt", encoding="utf-8") as f:
        system_prompt = f.read()

    try:
        response = invoke_with_retry(llm, [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ])
        parsed = json.loads(strip_markdown_fences(response.content))
    except Exception as exc:
        logger.error("Node | research | LLM call failed after retries | error=%s", str(exc)[:200])
        # Graceful fallback: return a single generic hypothesis
        fallback = {
            "title": "Fallback Research Hypothesis",
            "rationale": f"Research generation failed due to LLM error: {str(exc)[:200]}",
            "supporting_evidence": ["Generated as fallback due to transient API failure."],
            "currency_pairs": plan.get("target_pairs", ["EURUSD=X"]),
            "signal_horizon": plan.get("preferred_horizon", "hours") or "hours",
            "confidence": 0.3,
        }
        logger.info("Node | research | done | fallback due to error | %.2fs", time.time() - t0)
        return {"candidate_hypotheses": [fallback]}
    hypotheses = []
    for i, h in enumerate(parsed.get("hypotheses", [])):
        # Fill in missing fields with defaults to handle imperfect LLM output
        if "rationale" not in h:
            h["rationale"] = "No rationale provided by model."
        if "supporting_evidence" not in h or not h["supporting_evidence"]:
            h["supporting_evidence"] = ["No evidence provided."]
        if "currency_pairs" not in h or not h["currency_pairs"]:
            h["currency_pairs"] = plan.get("target_pairs", ["EURUSD=X"])
        if "signal_horizon" not in h:
            h["signal_horizon"] = plan.get("preferred_horizon", "hours") or "hours"
        if "confidence" not in h:
            h["confidence"] = 0.5

        try:
            validated = Hypothesis(**h)
            hypotheses.append(validated.model_dump())
        except Exception as e:
            logger.warning("Skipping invalid hypothesis #%d: %s", i + 1, e)

    # Ensure we always return at least 1 hypothesis
    if not hypotheses:
        logger.warning("No valid hypotheses generated — using fallback")
        hypotheses.append({
            "title": "Fallback Momentum Strategy",
            "rationale": "Default hypothesis due to generation failure.",
            "supporting_evidence": ["Generated as fallback."],
            "currency_pairs": plan.get("target_pairs", ["EURUSD=X"]),
            "signal_horizon": plan.get("preferred_horizon", "hours") or "hours",
            "confidence": 0.5,
        })

    logger.info("Node | research | done | valid=%d/attempted=%d | %.2fs",
                len(hypotheses), len(parsed.get("hypotheses", [])), time.time() - t0)
    return {"candidate_hypotheses": hypotheses}
