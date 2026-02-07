from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable, Set, Optional


def _run_yt_dlp(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "yt_dlp", *args],
        check=False,
        text=True,
        capture_output=True,
    )


def _parse_list_subs(output: str) -> tuple[Set[str], Set[str]]:
    """
    Robust parser for `yt-dlp --list-subs` output.

    Handles language ids like:
      - en
      - en-GB
      - en-j3PyPqV-e1s   (multiple hyphens / non-standard ids)
    """
    manual_langs: Set[str] = set()
    auto_langs: Set[str] = set()

    section: Optional[str] = None  # "manual" | "auto" | None

    for raw_line in output.splitlines():
        line = raw_line.rstrip()

        if "Available subtitles for" in line:
            section = "manual"
            continue
        if "Available automatic captions for" in line:
            section = "auto"
            continue
        if section not in {"manual", "auto"}:
            continue

        # Skip separators / empty lines
        if not line.strip() or set(line.strip()) <= {"-", " "}:
            continue

        # First token is the language id in yt-dlp tables
        parts = line.strip().split()
        if not parts:
            continue

        lang = parts[0].strip()
        # Skip header row
        if lang.lower() == "language":
            continue

        # Sanity check: language ids always contain at least one letter
        if not any(ch.isalpha() for ch in lang):
            continue

        if section == "manual":
            manual_langs.add(lang)
        else:
            auto_langs.add(lang)

    return manual_langs, auto_langs



def _filter_langs_by_prefix(prefix: str, langs: Iterable[str]) -> list[str]:
    prefix = prefix.lower()
    return sorted(
        l for l in langs
        if l.lower() == prefix or l.lower().startswith(prefix + "-")
    )


def download_youtube_subtitles(
    url: str,
    output_dir: str = "subs",
    lang_prefix: str = "en",
    prefer_manual: bool = True,
    sub_format: str = "vtt/srt/best",
) -> list[Path]:
    """
    Download ALL subtitles matching `lang_prefix*`.

    Fix vs previous version:
      - Uses an output template that DOES NOT collide across subtitle languages.
      - We avoid forcing the subtitle extension in the -o template.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Probe available subs
    probe = _run_yt_dlp(["--skip-download", "--list-subs", url])
    manual_langs, auto_langs = _parse_list_subs(probe.stdout + "\n" + probe.stderr)

    manual_matches = _filter_langs_by_prefix(lang_prefix, manual_langs)
    auto_matches = _filter_langs_by_prefix(lang_prefix, auto_langs)

    # IMPORTANT: base output WITHOUT ".%(ext)s" to prevent overwriting subtitle outputs
    # (yt-dlp will append: .<lang>.<ext> for subtitles)
    base_output = "%(title)s [%(id)s]"

    if prefer_manual and manual_matches:
        print(f"Downloading manual subtitles: {manual_matches}")
        _run_yt_dlp([
            "--skip-download",
            "--write-subs",
            "--sub-langs", ",".join(manual_matches),
            "--sub-format", sub_format,
            "--paths", f"home:{out}",
            "-o", base_output,
            url,
        ])
    elif auto_matches:
        print(f"No manual match. Downloading auto subtitles: {auto_matches}")
        _run_yt_dlp([
            "--skip-download",
            "--write-auto-subs",
            "--sub-langs", ",".join(auto_matches),
            "--sub-format", sub_format,
            "--paths", f"home:{out}",
            "-o", base_output,
            url,
        ])
    else:
        print(f"No subtitles found matching '{lang_prefix}*'")
        return []

    # Collect subtitle files
    subtitle_exts = {
        ".vtt", ".srt", ".ttml",
        ".srv1", ".srv2", ".srv3",
        ".ass", ".ssa", ".json", ".json3",
    }

    files = sorted(
        p for p in out.iterdir()
        if p.is_file() and p.suffix.lower() in subtitle_exts
    )

    return files


if __name__ == "__main__":
    video_url = "https://www.youtube.com/watch?v=PqVbypvxDto"

    subs = download_youtube_subtitles(
        url=video_url,
        lang_prefix="en",     # will match en-j3PyPqV-e1s and en-GB
        output_dir="subtitles",
        prefer_manual=True,
        sub_format="vtt/srt/best",
    )

    print("Downloaded:")
    for s in subs:
        print(" -", s)
