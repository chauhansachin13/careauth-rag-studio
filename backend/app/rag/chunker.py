"""Section-aware clinical policy Markdown parser and chunker."""

from __future__ import annotations

import re
from pathlib import Path

from app.schemas import PolicyChunkSchema, PolicySummary

CPT_PATTERN = re.compile(r"\b([A-Z]?\d{4,5}[A-Z]?)\b")


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    """Extract YAML-style frontmatter key/value pairs and markdown body."""
    if not raw_text.startswith("---"):
        return {}, raw_text
    parts = raw_text.split("---", 2)
    if len(parts) < 3:
        return {}, raw_text
    header_block, body = parts[1], parts[2]
    meta: dict[str, str] = {}
    for line in header_block.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        meta[key.strip()] = val.strip()
    return meta, body.strip()


def _extract_bullets(text: str) -> list[str]:
    """Return bullet lines from a section body."""
    bullets: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", stripped[2:].strip())
            bullets.append(clean)
    return bullets


def load_policies(policies_dir: Path) -> tuple[list[PolicySummary], list[PolicyChunkSchema]]:
    """Parse all policy markdown files into structured summaries and section chunks."""
    summaries: list[PolicySummary] = []
    chunks: list[PolicyChunkSchema] = []

    for md_path in sorted(policies_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)
        policy_id = meta.get("policy_id", md_path.stem.split("_")[0])
        title = meta.get("title", md_path.stem)
        specialty = meta.get("specialty", "General Clinical Policy")
        effective_date = meta.get("effective_date", "2026-01-01")
        policy_cpts = [c.strip() for c in meta.get("cpt_codes", "").split(",") if c.strip()]
        auth_days = int(meta.get("prior_auth_validity_days", "90"))
        appeal_days = int(meta.get("appeal_window_days", "60"))

        # Split body on level-2 markdown headings
        section_splits = re.split(r"(?m)^##\s+", body)
        section_titles: list[str] = []
        policy_chunk_count = 0

        for idx, block in enumerate(section_splits):
            block = block.strip()
            if not block or block.startswith("# "):
                continue
            lines = block.splitlines()
            section_title = lines[0].strip()
            section_body = "\n".join(lines[1:]).strip()
            if not section_body:
                continue

            section_titles.append(section_title)
            bullets = _extract_bullets(section_body)
            lower_title = section_title.lower()
            is_exclusion = "exclusion" in lower_title or "non-covered" in lower_title
            is_prereq = (
                "prerequisite" in lower_title
                or "step-therapy" in lower_title
                or "required" in lower_title
                or "criteria" in lower_title
            )
            found_cpts = sorted(
                set(policy_cpts)
                | {
                    m
                    for m in CPT_PATTERN.findall(section_body)
                    if m in policy_cpts or len(m) == 5
                }
            )
            # Keep CPT list clean (filter obvious non-CPT years/counts like 2026, 30, etc.)
            clean_cpts = [
                c
                for c in found_cpts
                if c in policy_cpts or (len(c) == 5 and (c.startswith(("7", "8", "9", "J", "E", "A", "H"))))
            ]
            enriched_content = (
                f"[{policy_id} | {title} | {section_title}]\n{section_body}"
            )
            chunks.append(
                PolicyChunkSchema(
                    chunk_id=f"{policy_id}::S{idx}",
                    policy_id=policy_id,
                    policy_title=title,
                    specialty=specialty,
                    section_title=section_title,
                    cpt_codes=clean_cpts or policy_cpts,
                    prerequisites=bullets if is_prereq else [],
                    exclusion_clauses=bullets if is_exclusion else [],
                    content=enriched_content,
                    token_count=len(enriched_content.split()),
                )
            )
            policy_chunk_count += 1

        summaries.append(
            PolicySummary(
                policy_id=policy_id,
                title=title,
                specialty=specialty,
                effective_date=effective_date,
                cpt_codes=policy_cpts,
                prior_auth_validity_days=auth_days,
                appeal_window_days=appeal_days,
                chunk_count=policy_chunk_count,
                sections=section_titles,
            )
        )

    return summaries, chunks
