import re
from pathlib import Path

def vtt_to_text(vtt_path: str) -> str:
    s = Path(vtt_path).read_text(encoding="utf-8", errors="ignore")

    lines = []
    for line in s.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.upper().startswith("WEBVTT"):
            continue
        if line.lower().startswith("kind: captions"):
            continue
        # timestamp cue line like: 00:00:01.000 --> 00:00:04.000
        if re.match(r"^\d{2}:\d{2}:\d{2}\.\d{3}\s+-->\s+\d{2}:\d{2}:\d{2}\.\d{3}", line):
            continue
        # cue settings / numbering
        if re.match(r"^\d+$", line):
            continue
        # remove simple inline tags
        line = re.sub(r"<[^>]+>", "", line)
        lines.append(line)

    text = "\n".join(lines)
    #text = re.sub(r"\s+", " ", text).strip()
    return text

def save_txt_from_vtt(vtt_path, txt_path = None) -> Path:
    vtt_path = Path(vtt_path)
    txt_path = Path(txt_path) if txt_path else vtt_path.with_suffix(".txt")
    txt_path.write_text(vtt_to_text(vtt_path), encoding="utf-8")
    return txt_path


if __name__ == "__main__":
    sample_vtt = Path("subtitles/The future of intelligence ｜ Demis Hassabis (Co-founder and CEO of DeepMind) [PqVbypvxDto].en-j3PyPqV-e1s.vtt")
    sample_txt = save_txt_from_vtt(sample_vtt)
    print(f"Converted {sample_vtt} to {sample_txt}")