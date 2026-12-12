"""Export the Antigravity JSONL session transcript to a clean Markdown file in ai_sessions/."""
import json
import os
import re

SRC = "/Users/lucky/.gemini/antigravity/brain/b207eb66-66a0-4564-81f9-5d28698cf05e/.system_generated/logs/transcript.jsonl"
OUT = "/Users/lucky/Downloads/spoken-grammar/ai_sessions/antigravity_session.md"


def clean_user(text):
    m = re.search(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", text, flags=re.S)
    return m.group(1).strip() if m else text.strip()


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    lines = ["# Antigravity AI Interaction Session Transcript\n",
             "Exported session log showing requirements analysis, dataset forensics, implementation, and verification.\n\n---\n"]
    with open(SRC) as f:
        for raw in f:
            row = json.loads(raw)
            t = row.get("type", "")
            ts = row.get("created_at", "")
            if t == "USER_INPUT":
                txt = clean_user(row.get("content", ""))
                if not txt or txt.startswith("The following is a <SYSTEM_MESSAGE>"):
                    continue
                lines.append(f"\n## User ({ts})\n\n{txt}\n")
            elif t == "PLANNER_RESPONSE":
                tools = row.get("tool_calls") or []
                content = (row.get("content") or "").strip()
                if tools:
                    summaries = ", ".join(f"`{tc.get('name')}`" for tc in tools)
                    lines.append(f"\n### Assistant Tool Calls ({ts}): {summaries}\n")
                if content:
                    lines.append(f"\n## Assistant ({ts})\n\n{content}\n")
    with open(OUT, "w") as f:
        f.write("\n".join(lines))
    print(f"Exported {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
