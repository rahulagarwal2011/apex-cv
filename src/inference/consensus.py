"""Multi-model consensus for borderline anomaly scores.

When Champion confidence falls in the ambiguous zone (0.45-0.55 relative margin),
queries multiple VLMs for a majority-vote decision instead of relying on a
single threshold.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from loguru import logger
from pydantic import BaseModel

from src.config import settings
from src.inference.infer import InferResult


class ConsensusVote(BaseModel):
    """Result of one model's vote."""
    model_name: str
    is_defective: bool
    confidence: float
    reasoning: str | None = None


class ConsensusResult(BaseModel):
    """Final consensus decision from multi-model voting."""
    frame_id: str
    votes: list[ConsensusVote]
    final_decision: bool
    vote_count_defective: int
    vote_count_good: int
    consensus_confidence: float
    timestamp: str


def is_borderline(result: InferResult, margin_pct: float = 5.0) -> bool:
    """Check if an inference result is in the borderline zone.

    Args:
        result: Inference result to evaluate.
        margin_pct: Percentage margin around threshold considered borderline.

    Returns:
        True if the score is within margin_pct of the threshold.
    """
    return result.confidence_margin_pct <= margin_pct


def get_consensus(
    result: InferResult,
    image_path: Path,
) -> ConsensusResult:
    """Query multiple VLMs and return majority-vote consensus.

    Currently supports: Anthropic Claude as the primary voter.
    Falls back to the Champion's own score if VLM calls fail.

    Args:
        result: The borderline inference result.
        image_path: Path to the image being evaluated.

    Returns:
        ConsensusResult with votes and final decision.
    """
    votes: list[ConsensusVote] = []

    # Vote 1: Champion model's own decision (always available)
    votes.append(ConsensusVote(
        model_name="patchcore_champion",
        is_defective=result.is_defective,
        confidence=result.anomaly_score,
        reasoning=f"Anomaly score {result.anomaly_score:.4f} vs threshold {result.threshold_used:.4f}",
    ))

    # Vote 2: Anthropic Claude Vision
    claude_vote = _query_claude_vision(image_path)
    if claude_vote:
        votes.append(claude_vote)

    # Vote 3: If Challenger model is active, use its decision
    challenger_vote = _get_challenger_vote(result)
    if challenger_vote:
        votes.append(challenger_vote)

    # Majority vote
    defective_votes = sum(1 for v in votes if v.is_defective)
    good_votes = len(votes) - defective_votes
    final_decision = defective_votes > good_votes

    avg_confidence = sum(v.confidence for v in votes) / len(votes) if votes else 0.5

    consensus = ConsensusResult(
        frame_id=result.filename,
        votes=votes,
        final_decision=final_decision,
        vote_count_defective=defective_votes,
        vote_count_good=good_votes,
        consensus_confidence=round(avg_confidence, 4),
        timestamp=datetime.now().isoformat(),
    )

    # Log consensus to borderline directory
    _log_consensus(consensus, image_path)

    logger.info(
        "Consensus for {}: {} ({}/{} votes defective)",
        result.filename,
        "DEFECTIVE" if final_decision else "GOOD",
        defective_votes, len(votes),
    )

    return consensus


def _query_claude_vision(image_path: Path) -> ConsensusVote | None:
    """Query Anthropic Claude for a defect classification vote."""
    api_key = os.environ.get(settings.vlm.api_key_env)
    if not api_key:
        logger.debug("No Anthropic API key — skipping Claude vote")
        return None

    try:
        import anthropic
        import base64

        client = anthropic.Anthropic(api_key=api_key)

        with open(image_path, "rb") as f:
            image_data = base64.standard_b64encode(f.read()).decode("utf-8")

        media_type = "image/jpeg"
        if image_path.suffix.lower() == ".png":
            media_type = "image/png"

        response = client.messages.create(
            model=settings.vlm.model,
            max_tokens=256,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                    {"type": "text", "text": (
                        "This is an automotive interior trim panel image from a QA inspection. "
                        "Is this part DEFECTIVE or GOOD? Respond with JSON only: "
                        '{"is_defective": true/false, "confidence": 0.0-1.0, "reasoning": "brief explanation"}'
                    )},
                ],
            }],
        )

        text = response.content[0].text.strip()
        # Parse JSON from response
        if "{" in text:
            json_str = text[text.index("{"):text.rindex("}") + 1]
            data = json.loads(json_str)
            return ConsensusVote(
                model_name=f"claude_{settings.vlm.model}",
                is_defective=bool(data.get("is_defective", False)),
                confidence=float(data.get("confidence", 0.5)),
                reasoning=data.get("reasoning"),
            )
    except Exception:
        logger.exception("Claude Vision consensus query failed")

    return None


def _get_challenger_vote(result: InferResult) -> ConsensusVote | None:
    """Get Challenger model's vote if available in the inference log."""
    try:
        import sqlite3
        conn = sqlite3.connect(str(settings.mlops.sqlite_db_path))
        cursor = conn.execute(
            "SELECT challenger_score, challenger_decision FROM inference_log WHERE frame_id = ? ORDER BY id DESC LIMIT 1",
            (result.filename,),
        )
        row = cursor.fetchone()
        conn.close()

        if row and row[0] is not None:
            return ConsensusVote(
                model_name="patchcore_challenger",
                is_defective=bool(row[1]),
                confidence=float(row[0]),
                reasoning=f"Challenger score: {row[0]:.4f}",
            )
    except Exception:
        logger.debug("Challenger vote unavailable")

    return None


def _log_consensus(consensus: ConsensusResult, image_path: Path) -> None:
    """Save consensus result to borderline log directory."""
    log_dir = Path("data/borderline")
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / "consensus_log.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(consensus.model_dump_json() + "\n")
