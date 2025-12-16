import argparse
import asyncio
import os
import re
import sys
import textwrap
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Optional

from agents import Agent, Runner


DEFAULT_STYLES: dict[str, str] = {
    "concise": "Concise, no filler. Prefer bullet points. Keep it short but complete.",
    "eli5": "Explain like I'm 5. Use simple words and short sentences. Avoid jargon.",
    "expert": "Assume the reader is an expert in the relevant field. Keep technical details; avoid over-explaining basics.",
}


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._ignore_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:  # type: ignore[override]
        if tag in {"script", "style", "noscript"}:
            self._ignore_depth += 1

    def handle_endtag(self, tag: str) -> None:  # type: ignore[override]
        if tag in {"script", "style", "noscript"} and self._ignore_depth > 0:
            self._ignore_depth -= 1
        if tag in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:  # type: ignore[override]
        if self._ignore_depth:
            return
        text = data.strip()
        if text:
            self._chunks.append(text)
            self._chunks.append(" ")

    def text(self) -> str:
        raw = "".join(self._chunks)
        raw = re.sub(r"[ \t]+\n", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        raw = re.sub(r"[ \t]{2,}", " ", raw)
        return raw.strip()


@dataclass(frozen=True)
class SourceContent:
    text: str
    origin: str
    content_type: Optional[str] = None


def _looks_like_html(content_type: Optional[str], source: str, body_preview: str) -> bool:
    if content_type and "html" in content_type.lower():
        return True
    if source.lower().endswith((".html", ".htm")):
        return True
    return "<html" in body_preview.lower() or "<body" in body_preview.lower()


def _read_local_file(path: str) -> SourceContent:
    with open(path, "rb") as f:
        data = f.read()
    text = data.decode("utf-8", errors="replace")
    content_type: Optional[str] = None
    if _looks_like_html(None, path, text[:2000]):
        parser = _HTMLTextExtractor()
        parser.feed(text)
        text = parser.text()
        content_type = "text/html"
    return SourceContent(text=text, origin=os.path.abspath(path), content_type=content_type)


def _fetch_url(url: str, timeout_s: int = 20) -> SourceContent:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "summariser/0.1 (+https://example.invalid)",
            "Accept": "text/*,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        content_type = resp.headers.get("content-type")
        raw = resp.read()
    if content_type and any(x in content_type.lower() for x in ("application/pdf", "application/zip")):
        raise ValueError(f"Unsupported content-type: {content_type}")
    charset = "utf-8"
    if content_type:
        match = re.search(r"charset=([^\s;]+)", content_type, flags=re.IGNORECASE)
        if match:
            charset = match.group(1).strip("\"'")
    text = raw.decode(charset, errors="replace")
    if _looks_like_html(content_type, url, text[:2000]):
        parser = _HTMLTextExtractor()
        parser.feed(text)
        text = parser.text()
    return SourceContent(text=text, origin=url, content_type=content_type)


def load_text_from_source(source: str) -> SourceContent:
    parsed = urllib.parse.urlparse(source)
    if parsed.scheme in {"http", "https"}:
        return _fetch_url(source)
    if parsed.scheme == "file":
        path = urllib.request.url2pathname(parsed.path)
        return _read_local_file(path)
    return _read_local_file(source)


def _build_summary_prompt(
    *,
    original_text: str,
    style_name: str,
    style_instructions: str,
    previous_summary: Optional[str],
    critique: Optional[str],
) -> str:
    if previous_summary and critique:
        return textwrap.dedent(
            f"""
            You are a summarisation assistant.
            Style: {style_name}
            Style instructions: {style_instructions}

            Revise the summary using the critique. Preserve accuracy and cover key points.

            CRITIQUE:
            {critique}

            PREVIOUS SUMMARY:
            {previous_summary}

            ORIGINAL TEXT:
            {original_text}
            """
        ).strip()

    return textwrap.dedent(
        f"""
        You are a summarisation assistant.
        Style: {style_name}
        Style instructions: {style_instructions}

        Produce the best possible summary of the ORIGINAL TEXT.
        """
    ).strip() + "\n\nORIGINAL TEXT:\n" + original_text


def _build_critique_prompt(
    *,
    original_text: str,
    summary: str,
    style_name: str,
    style_instructions: str,
) -> str:
    return textwrap.dedent(
        f"""
        You are a strict editor.
        Judge whether the SUMMARY is a high-quality summary of the ORIGINAL TEXT in the requested style.

        Style: {style_name}
        Style instructions: {style_instructions}

        Return EXACTLY one of:
        - GOOD
        - BAD: <a concise, actionable critique>

        Be strict about:
        - factual accuracy (no hallucinations)
        - covering key points from the original that meets the expected style
        - avoiding filler / verbosity
        - matching the requested style

        ORIGINAL TEXT:
        {original_text}

        SUMMARY:
        {summary}
        """
    ).strip()


def _normalize_verdict(text: str) -> tuple[str, Optional[str]]:
    stripped = text.strip()
    if stripped == "GOOD":
        return "GOOD", None
    if stripped.startswith("BAD"):
        # Accept "BAD" or "BAD: ..." or "BAD - ..."
        critique = stripped[3:].lstrip(" :\t-").strip()
        return "BAD", critique or None
    return "BAD", stripped


async def summarise_with_critique_loop(
    *,
    original_text: str,
    style_name: str,
    style_instructions: str,
    max_iterations: int,
) -> tuple[str, int]:
    summary_agent = Agent(
        name="Summary agent",
        instructions=(
            "You summarise text exactly as requested. "
            "Never invent facts. If the source is unclear, say so briefly."
        ),
    )
    critique_agent = Agent(
        name="Critique agent",
        instructions=(
            "You critique summaries against source text. "
            "Respond only with GOOD or BAD: <critique>."
        ),
    )

    previous_summary: Optional[str] = None
    critique: Optional[str] = None

    for iteration in range(1, max_iterations + 1):
        summary_prompt = _build_summary_prompt(
            original_text=original_text,
            style_name=style_name,
            style_instructions=style_instructions,
            previous_summary=previous_summary,
            critique=critique,
        )
        summary_result = await Runner.run(summary_agent, input=summary_prompt)
        summary = (summary_result.final_output or "").strip()

        critique_prompt = _build_critique_prompt(
            original_text=original_text,
            summary=summary,
            style_name=style_name,
            style_instructions=style_instructions,
        )
        critique_result = await Runner.run(critique_agent, input=critique_prompt)
        verdict, critique = _normalize_verdict(critique_result.final_output or "")

        if verdict == "GOOD":
            return summary, iteration

        previous_summary = summary

    return previous_summary or "", max_iterations


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="summariser",
        description="Summarise text from a local file or HTTPS URL using the OpenAI Agents SDK.",
    )
    parser.add_argument(
        "source",
        help="Local filepath, file:// URL, or https:// URL",
    )
    style_group = parser.add_mutually_exclusive_group()
    style_group.add_argument(
        "--style",
        default="concise",
        help="Summary style: concise, eli5, expert (or provide custom instructions).",
    )
    style_group.add_argument(
        "--style-file",
        help="Path to a local file containing custom style instructions.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum critique/revise iterations.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=40_000,
        help="Maximum characters of source text to send to the model (extra is truncated).",
    )
    return parser.parse_args(argv)


def _resolve_style(style: str, style_file: Optional[str]) -> tuple[str, str]:
    if style_file:
        content = _read_local_file(style_file).text.strip()
        if not content:
            raise ValueError(f"Style file is empty: {style_file}")
        return os.path.basename(style_file), content

    style_key = style.lower().strip()
    if style_key in DEFAULT_STYLES:
        return style_key, DEFAULT_STYLES[style_key]
    return style.strip(), style.strip()


async def _amain(argv: list[str]) -> int:
    args = _parse_args(argv)
    try:
        style_name, style_instructions = _resolve_style(args.style, args.style_file)
    except OSError as e:
        print(f"Failed to read style file: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2

    content = load_text_from_source(args.source)
    text = content.text.strip()
    if not text:
        print("No text found in source.", file=sys.stderr)
        return 2

    truncated = False
    if args.max_chars and len(text) > args.max_chars:
        text = text[: args.max_chars]
        truncated = True

    if truncated:
        text = (
            "NOTE: The original content was truncated to fit the configured limit.\n\n"
            + text
        )

    summary, used_iters = await summarise_with_critique_loop(
        original_text=text,
        style_name=style_name,
        style_instructions=style_instructions,
        max_iterations=args.max_iterations,
    )

    if used_iters >= args.max_iterations:
        print(
            f"(Reached max iterations={args.max_iterations}; returning best attempt.)\n",
            file=sys.stderr,
        )

    print(summary)
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_amain(sys.argv[1:])))


if __name__ == "__main__":
    main()
