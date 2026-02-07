"""
youtube_cc_summarizer_no_timestamps.py

Summarize long YouTube transcripts (plain text .txt, no timestamps) into:
- a clean set of topics
- key insights per topic
- actionable insights + open questions

Install:
  pip install openai tiktoken

Run:
  export OPENAI_API_KEY="..."
  python youtube_cc_summarizer_no_timestamps.py --in transcript.txt --out summary.json

Notes:
- Uses a hierarchical (map-reduce) summarization so long transcripts (~1 hour) work well.
- Uses JSON Schema structured output to reliably get valid JSON.
"""

from __future__ import annotations

import argparse
import json
import os
from dotenv import load_dotenv
load_dotenv()
import re
from dataclasses import dataclass
from typing import Any, Dict, List

import tiktoken
from openai import OpenAI


# ---------------------------
# Text cleanup
# ---------------------------

def read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_txt_file(path: str, text: str) -> None:

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def normalize_transcript(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # collapse repeated spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


# ---------------------------
# Chunking by tokens
# ---------------------------

@dataclass
class Chunk:
    index: int
    text: str
    token_count: int


class TokenChunker:
    def __init__(self, model: str, chunk_tokens: int = 1800, overlap_tokens: int = 150):
        self.model = model
        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.enc = tiktoken.encoding_for_model(model)

    def chunk(self, text: str) -> List[Chunk]:
        tokens = self.enc.encode(text)
        chunks: List[Chunk] = []

        start = 0
        idx = 0
        n = len(tokens)

        while start < n:
            end = min(start + self.chunk_tokens, n)
            chunk_tokens = tokens[start:end]
            chunk_text = self.enc.decode(chunk_tokens)
            chunks.append(Chunk(index=idx, text=chunk_text, token_count=len(chunk_tokens)))

            idx += 1
            if end >= n:
                break

            # overlap for continuity
            start = max(0, end - self.overlap_tokens)

        return chunks


# ---------------------------
# Agent
# ---------------------------

class YouTubeCCSummarizerAgent:
    """
    Long-transcript summarizer (plain text, no timestamps).

    MAP: chunk -> chunk_notes JSON
    REDUCE: chunk_notes -> final video_summary JSON
    """

    def __init__(self, model: str = "gpt-5-mini", reasoning_effort: str = "low"):
        self.client = OpenAI()
        self.model = model
        self.reasoning_effort = reasoning_effort

    # ---- Schemas (Structured Outputs) ----

    @staticmethod
    def chunk_notes_schema() -> Dict[str, Any]:
        return {
            "name": "chunk_notes",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "chunk_index": {"type": "integer"},
                    "candidate_topics": {"type": "array", "items": {"type": "string"}},
                    "main_points": {"type": "array", "items": {"type": "string"}},
                    "key_insights": {"type": "array", "items": {"type": "string"}},
                    "claims_or_assertions": {"type": "array", "items": {"type": "string"}},
                    "examples_or_stories": {"type": "array", "items": {"type": "string"}},
                    "definitions_or_terms": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "chunk_index",
                    "candidate_topics",
                    "main_points",
                    "key_insights",
                    "claims_or_assertions",
                    "examples_or_stories",
                    "definitions_or_terms",
                ],
            },
        }

    # ---- Core call ----

    def _responses_json(
        self,
        *,
        instructions: str,
        input_text: str,
        json_schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        resp = self.client.responses.parse(
            model=self.model,
            reasoning={"effort": self.reasoning_effort},
            instructions=instructions,
            input=input_text,
            text_format={"type": "json_schema", "json_schema": json_schema},
        )
        return json.loads(resp.output_text)

    # ---- Public API ----

    def summarize_transcript(
        self,
        transcript_text: str,
        *,
        chunk_tokens: int = 1800,
        overlap_tokens: int = 150,
        max_topics: int = 12,
    ) -> str:
        transcript_text = normalize_transcript(transcript_text)

        chunker = TokenChunker(self.model, chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens)
        chunks = chunker.chunk(transcript_text)
        print(f"Length of chunks: {len(chunks)}")
        # MAP step
        notes: List[Dict[str, Any]] = []
        for c in chunks:
            instructions = (
                "You are a careful note-taking assistant.\n"
                "You will be given ONE chunk of a YouTube transcript (plain text).\n"
                "Extract concise, faithful notes.\n"
                "Rules:\n"
                "- Do NOT invent facts.\n"
                "- Prefer short bullet-like sentences.\n"
                "- candidate_topics should be short noun phrases (2–6 words).\n"
                "- key_insights should be higher-level takeaways (not just restating).\n"
            )

            input_text = f"Chunk index: {c.index}\n\nTRANSCRIPT CHUNK:\n{c.text}"

            resp = self.client.responses.parse(
                model=self.model,
                reasoning={"effort": self.reasoning_effort},
                instructions=instructions,
                input=input_text,
                text_format={"type": "json_schema", "json_schema": self.chunk_notes_schema()},
            )
            chunk_notes = json.loads(resp.output_text)

            chunk_notes["chunk_index"] = c.index  # enforce correct index
            notes.append(chunk_notes)
            print(f"Processed chunk {c.index}, tokens: {c.token_count}")

        # REDUCE step
        reduce_instructions = """
            You are a senior analyst and technical writer.

You will receive structured notes extracted from multiple chunks of a long YouTube transcript (plain text subtitles, no timestamps). Your job is to write a cohesive, readable summary of the entire video for a smart reader who did not watch it.

Hard rules:
- Do NOT invent details. If something is unclear or unsupported, say so briefly.
- Remove redundancy: merge repeated points across chunks; prioritize what the video emphasizes.
- Prefer concrete insights over generic phrasing. Use specific terms and claims from the notes.
- Keep it skimmable with clear headings and bullets.

Write the summary using EXACTLY this structure:

# Overview (3–6 sentences)
Explain what the video is about, the intended audience, and the main through-line/argument.

# Main topics and insights
Provide 6–12 topics. For each topic, use the following format:

## <Topic title>
- What the speaker covers: <1–2 sentences>
- Key insights:
  - <insight 1>
  - <insight 2>
  - <optional insight 3>
- Evidence / reasoning used (brief):
  - <a short bullet referencing what was argued, compared, or concluded>
- Examples (if any):
  - <example/story/case study in one bullet>
- Practical takeaways:
  - <what a viewer should do/remember>

# Synthesis (5–10 bullets)
List the most important cross-cutting takeaways that connect multiple topics. These should feel like “what you learn by watching the whole video.”

# Caveats / open questions (optional)
If the notes suggest uncertainty, missing evidence, or unresolved questions, list them as bullets. Only include this section if you have at least 2 meaningful items.

Quality checklist before you finalize:
- Did you cover the full span of the notes (not only the first chunks)?
- Are the topic titles non-overlapping and specific?
- Do “insights” go beyond restating “what was said”?
- Is the result concise but not shallow?
"""

        reduce_input = json.dumps({"chunk_notes": notes}, ensure_ascii=False)

        final = self.client.responses.create(
            model=self.model,
            reasoning={"effort": self.reasoning_effort},
            instructions=instructions,
            input=reduce_input,
        )

        return final.output_text


# ---------------------------
# CLI
# ---------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True, help="Path to transcript .txt")
    parser.add_argument("--out", dest="out_path", required=True, help="Path to output .txt")
    parser.add_argument("--model", default="gpt-5-mini", help="Model name (default: gpt-5-mini)")
    parser.add_argument("--chunk_tokens", type=int, default=1800)
    parser.add_argument("--overlap_tokens", type=int, default=150)
    parser.add_argument("--max_topics", type=int, default=12)
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")

    transcript = read_text_file(args.in_path)

    agent = YouTubeCCSummarizerAgent(model=args.model, reasoning_effort="low")
    summary = agent.summarize_transcript(
        transcript,
        chunk_tokens=args.chunk_tokens,
        overlap_tokens=args.overlap_tokens,
        max_topics=args.max_topics,
    )

    write_txt_file(args.out_path, summary)
    print(f"Wrote: {args.out_path}")


if __name__ == "__main__":
    main()
