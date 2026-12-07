"""Transparent validation proxy. Counts JSON-RPC stdout lines without recording scientific payloads."""

import json
import signal
import subprocess
import sys
import threading
from pathlib import Path


def main():
    report = Path(sys.argv[1])
    child = subprocess.Popen(
        [sys.executable, "-m", "mcp_server", "--transport", "stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
    )
    counts = {"stdout_lines": 0, "invalid_jsonrpc_lines": 0}

    def outgoing():
        for line in child.stdout:
            counts["stdout_lines"] += 1
            try:
                value = json.loads(line)
                if value.get("jsonrpc") != "2.0":
                    counts["invalid_jsonrpc_lines"] += 1
            except (ValueError, AttributeError):
                counts["invalid_jsonrpc_lines"] += 1
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()

    worker = threading.Thread(target=outgoing, daemon=True)
    worker.start()

    def stop(*_):
        if child.poll() is None:
            child.terminate()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for line in sys.stdin.buffer:
            child.stdin.write(line)
            child.stdin.flush()
        child.stdin.close()
        child.wait(timeout=15)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=10)
        worker.join(timeout=5)
        report.write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
