"""Claude writers of a round through the headless Claude Code CLI (wrapper cli-v1).

Usage:
    python scripts/claude_writer_cli.py --round-dir DIR --work-root DIR [--kind KIND ...] \
        [--only PACKET_ID ...] [--limit N] [--workers 3] [--claude claude] [--timeout 900] \
        [--transcripts-root ~/.claude/projects]

DIR is a local copy of RUN/round-R holding packets.jsonl. Replies go to DIR/replies/KIND/ (the
path ingest reads), call records to DIR/agent_calls/. The logic and its rules live in
``pcb.writer_cli`` so they are tested with the package.
"""

from pcb.writer_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
