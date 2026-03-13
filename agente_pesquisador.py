#!/usr/bin/env python3
"""
Deep Research Agent — Agente de Pesquisa Profunda
Uses Claude + DuckDuckGo + web scraping to research topics autonomously.
Only requires ANTHROPIC_API_KEY in environment.
"""

import hashlib
import json
import logging
import os
import random
import sys
import time

import anthropic
import requests
import trafilatura
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

# ---------------------------------------------------------------------------
# Logging — errors go to errors.log, progress goes to stdout
# ---------------------------------------------------------------------------
logging.basicConfig(
    filename="errors.log",
    level=logging.ERROR,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CACHE_DIR_PAGES = "./cache/pages"
CACHE_DIR_SEARCHES = "./cache/searches"

HEADERS = [
    {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
    {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
    {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
]

# ---------------------------------------------------------------------------
# Prompts — exactly as specified
# ---------------------------------------------------------------------------
DECIDE_PROMPT = """
You are a deep research agent. Your job is to systematically research a topic by deciding what to search next.

TOPIC: {topic}

SEARCHES ALREADY DONE: {history}

DATA COLLECTED SO FAR:
{collected_summary}

IDENTIFIED GAPS: {gaps}

Based on what you know and what's missing, decide the single most important search query to run next.

Rules:
- Never repeat a query already done
- Always move toward filling the most critical gap
- Prefer specific queries over generic ones
- If you have enough data, return null

Respond ONLY with valid JSON:
{{
    "next_query": "the search query" or null,
    "reasoning": "why this query",
    "priority_gap": "which gap this fills"
}}
"""

ANALYZE_PROMPT = """
You are analyzing search results for deep research.

RESEARCH TOPIC: {topic}

SEARCH QUERY USED: {query}

RESULTS FOUND:
{results}

Extract all valuable information. Be specific about:
- Concrete data points (numbers, dates, percentages)
- Named sources and institutions
- Key quotes worth preserving
- Contradictions between sources
- What this confirms vs what's still unclear

Respond ONLY with valid JSON:
{{
    "insights": "detailed analysis of findings",
    "key_data_points": ["list of specific facts with sources"],
    "contradictions": ["any conflicting information found"],
    "gaps": ["what's still missing after this search"],
    "source_quality": "HIGH/MEDIUM/LOW with reasoning",
    "continue_research": true/false
}}
"""

REPORT_PROMPT = """
You are producing a final research report in Brazilian Portuguese.

RESEARCH TOPIC: {topic}

ALL DATA COLLECTED ACROSS {rounds} RESEARCH ROUNDS:
{all_data}

Produce a complete, structured technical report with:

## 1. SUMÁRIO EXECUTIVO
(3-5 paragraphs, most important findings)

## 2. DADOS QUANTITATIVOS
(all numbers found, with source and date)

## 3. ANÁLISE QUALITATIVA
(patterns, themes, contradictions)

## 4. FONTES E CONFIABILIDADE
(list all sources found, rate each: ALTA/MÉDIA/BAIXA)

## 5. LACUNAS IDENTIFICADAS
(what research could not find — important for credibility)

## 6. CONCLUSÕES E RECOMENDAÇÕES
(direct, actionable, no filler)

Style rules:
- Direct language, zero filler
- Every claim must reference a source
- If uncertain, say so explicitly
- Brazilian Portuguese throughout
"""

# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _ensure_cache_dirs():
    os.makedirs(CACHE_DIR_PAGES, exist_ok=True)
    os.makedirs(CACHE_DIR_SEARCHES, exist_ok=True)


def _cache_key(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def _read_cache(directory: str, key: str):
    path = os.path.join(directory, f"{key}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _write_cache(directory: str, key: str, data):
    _ensure_cache_dirs()
    path = os.path.join(directory, f"{key}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Search — DuckDuckGo (free, no API key needed)
# ---------------------------------------------------------------------------

def search_all(query: str, max_results: int = 10) -> list[dict]:
    """Search using DuckDuckGo. Returns list of {title, url, snippet}."""
    key = _cache_key(query)
    cached = _read_cache(CACHE_DIR_SEARCHES, key)
    if cached is not None:
        print(f"  [cache hit] search: {query[:60]}")
        return cached

    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                })
    except Exception as e:
        log.error("DuckDuckGo search failed for '%s': %s", query, e)
        print(f"  [warning] Search failed: {e}")

    _write_cache(CACHE_DIR_SEARCHES, key, results)
    return results


# ---------------------------------------------------------------------------
# Content fetching — fallback chain
# ---------------------------------------------------------------------------

def _trafilatura_extract(url: str) -> str | None:
    downloaded = trafilatura.fetch_url(url)
    if downloaded:
        text = trafilatura.extract(downloaded)
        if text and len(text) > 100:
            return text
    return None


def _beautifulsoup_extract(url: str) -> str | None:
    headers = random.choice(HEADERS)
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    # Remove scripts and styles
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    if text and len(text) > 100:
        return text
    return None


def fetch_page_content(url: str) -> str | None:
    """Fetch page content with fallback chain and caching."""
    key = _cache_key(url)
    cached = _read_cache(CACHE_DIR_PAGES, key)
    if cached is not None:
        return cached.get("content")

    content = None

    # Fallback chain: trafilatura → beautifulsoup
    for extractor_name, extractor_fn in [
        ("trafilatura", _trafilatura_extract),
        ("beautifulsoup", _beautifulsoup_extract),
    ]:
        try:
            content = extractor_fn(url)
            if content:
                break
        except Exception as e:
            log.error("%s failed for %s: %s", extractor_name, url, e)
            continue

    _write_cache(CACHE_DIR_PAGES, key, {"url": url, "content": content})

    # Rate limiting
    time.sleep(2)

    return content


# ---------------------------------------------------------------------------
# Claude calls
# ---------------------------------------------------------------------------

client = anthropic.Anthropic()


def _call_claude(prompt: str, max_tokens: int = 2000) -> str:
    """Call Claude and return the text response."""
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def _parse_json_response(text: str) -> dict:
    """Parse JSON from Claude's response, tolerating markdown fences."""
    text = text.strip()
    if text.startswith("```"):
        # Remove ```json ... ``` wrapper
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Agent functions
# ---------------------------------------------------------------------------

def _summarize_collected(collected_data: list[dict]) -> str:
    """Create a compact summary of collected data for the prompt."""
    if not collected_data:
        return "(nothing yet)"
    parts = []
    for entry in collected_data:
        parts.append(
            f"Round {entry['round']}: query='{entry['query']}' → "
            f"{entry['analysis'][:300]}"
        )
    return "\n".join(parts)


def decide_next_query(
    topic: str,
    history: list[str],
    gaps: list[str],
    collected: list[dict],
) -> str | None:
    """Ask Claude to decide the next search query."""
    prompt = DECIDE_PROMPT.format(
        topic=topic,
        history=json.dumps(history, ensure_ascii=False),
        collected_summary=_summarize_collected(collected),
        gaps=json.dumps(gaps, ensure_ascii=False),
    )
    raw = _call_claude(prompt, max_tokens=500)
    try:
        decision = _parse_json_response(raw)
        next_q = decision.get("next_query")
        reasoning = decision.get("reasoning", "")
        if reasoning:
            print(f"  Reasoning: {reasoning}")
        return next_q
    except (json.JSONDecodeError, KeyError) as e:
        log.error("Failed to parse decide response: %s — raw: %s", e, raw[:500])
        return None


def analyze_batch(
    results: list[dict],
    topic: str,
    query: str,
    context: list[dict],
) -> dict:
    """Ask Claude to analyze a batch of search results."""
    # Build results text with full content where available
    results_text = []
    for i, r in enumerate(results, 1):
        entry = f"[{i}] {r['title']}\n    URL: {r['url']}\n    Snippet: {r['snippet']}"
        if r.get("full_content"):
            # Truncate to avoid exceeding context
            content = r["full_content"][:3000]
            entry += f"\n    Full content (truncated): {content}"
        results_text.append(entry)

    prompt = ANALYZE_PROMPT.format(
        topic=topic,
        query=query,
        results="\n\n".join(results_text),
    )
    raw = _call_claude(prompt, max_tokens=2000)
    try:
        return _parse_json_response(raw)
    except (json.JSONDecodeError, KeyError) as e:
        log.error("Failed to parse analysis response: %s — raw: %s", e, raw[:500])
        return {
            "insights": raw[:1000],
            "key_data_points": [],
            "contradictions": [],
            "gaps": ["analysis parsing failed — need to retry"],
            "source_quality": "LOW — parsing error",
            "continue_research": True,
        }


def generate_report(collected_data: list[dict], topic: str) -> str:
    """Ask Claude to produce the final structured report."""
    # Prepare data — trim full_content from results to fit context
    trimmed = []
    for entry in collected_data:
        trimmed_entry = {
            "round": entry["round"],
            "query": entry["query"],
            "analysis": entry["analysis"],
            "new_gaps": entry["new_gaps"],
            "results_summary": [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("snippet", ""),
                }
                for r in entry.get("results", [])
            ],
        }
        trimmed.append(trimmed_entry)

    prompt = REPORT_PROMPT.format(
        topic=topic,
        rounds=len(collected_data),
        all_data=json.dumps(trimmed, ensure_ascii=False, indent=2),
    )
    return _call_claude(prompt, max_tokens=8000)


# ---------------------------------------------------------------------------
# Main research loop — exactly as specified
# ---------------------------------------------------------------------------

def research_loop(topic: str, max_rounds: int = 8) -> str:
    """Run the full research loop and return the final report."""
    _ensure_cache_dirs()

    collected_data = []
    search_history = []
    gaps = ["initial research needed"]

    for round_num in range(max_rounds):

        # 1. Claude decides what to search
        next_query = decide_next_query(
            topic=topic,
            history=search_history,
            gaps=gaps,
            collected=collected_data,
        )

        if next_query is None:
            print("\nResearch complete — agent has enough data.")
            break

        print(f"\nRound {round_num + 1}: Searching '{next_query}'")

        # 2. Search all sources
        search_results = search_all(next_query)

        # 3. Fetch full content from top 5 URLs
        for result in search_results[:5]:
            url = result.get("url", "")
            if url:
                print(f"  Fetching: {url[:80]}...")
                content = fetch_page_content(url)
                result["full_content"] = content

        # 4. Claude analyzes results
        analysis = analyze_batch(
            results=search_results,
            topic=topic,
            query=next_query,
            context=collected_data,
        )

        # 5. Update state
        collected_data.append({
            "round": round_num + 1,
            "query": next_query,
            "results": search_results,
            "analysis": analysis.get("insights", ""),
            "new_gaps": analysis.get("gaps", []),
        })

        search_history.append(next_query)
        gaps = analysis.get("gaps", [])

        # 6. Show progress
        insights_preview = analysis.get("insights", "")[:200]
        print(f"  Found: {insights_preview}...")
        print(f"  Still missing: {gaps}")

        if not analysis.get("continue_research", True):
            print("\nAgent decided research is sufficient.")
            break

    # Final report
    print("\n=== Generating final report ===")
    report = generate_report(collected_data, topic)

    # Save outputs
    _save_outputs(report, collected_data)

    return report


# ---------------------------------------------------------------------------
# Output saving
# ---------------------------------------------------------------------------

def _save_outputs(report: str, collected_data: list[dict]):
    """Save report.md, data.json, and sources.txt."""

    # report.md
    with open("report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("Saved: report.md")

    # data.json — strip full_content to keep file manageable
    export_data = []
    for entry in collected_data:
        export_entry = dict(entry)
        export_entry["results"] = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": r.get("snippet", ""),
                "has_full_content": bool(r.get("full_content")),
            }
            for r in entry.get("results", [])
        ]
        export_data.append(export_entry)

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)
    print("Saved: data.json")

    # sources.txt — all unique URLs
    all_urls = set()
    for entry in collected_data:
        for r in entry.get("results", []):
            url = r.get("url", "")
            if url:
                all_urls.add(url)

    with open("sources.txt", "w", encoding="utf-8") as f:
        for url in sorted(all_urls):
            f.write(url + "\n")
    print(f"Saved: sources.txt ({len(all_urls)} unique URLs)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    topic = (
        "Caxias do Sul RS planejamento urbano infraestrutura dados 2024"
        if len(sys.argv) < 2
        else " ".join(sys.argv[1:])
    )

    print(f"Starting deep research on: {topic}")
    print("=" * 60)

    result = research_loop(topic, max_rounds=8)

    print("\n" + "=" * 60)
    print("FINAL REPORT:")
    print("=" * 60)
    print(result)
