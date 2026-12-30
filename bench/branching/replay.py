"""Replay a deterministic branching chat on a private ninfer-serve process."""

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import random
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SUBJECTS = "pump fan router valve sensor battery printer antenna boiler lamp camera drill".split()
EVENTS = [
    "was replaced after a leak",
    "restarted twice during the night",
    "passed its yearly inspection",
    "reported a wrong temperature",
    "was moved to the second floor",
    "ran for nine days without a fault",
    "lost power for eleven minutes",
    "needs a new cable before winter",
]


def document(lines, seed):
    pick = random.Random(seed)
    return [
        f"{n}. The {pick.choice(SUBJECTS)} in room {pick.randint(100, 999)} {pick.choice(EVENTS)}."
        for n in range(1, lines + 1)
    ]


def trace(lines, number=1, edit=None, seed=42):
    entries = document(lines, seed)
    if edit is not None:
        entries[edit] = f"{edit + 1}. The lift in room 901 was repaired."
    return [
        {"role": "system", "content": "You review maintenance logs. Reply briefly."},
        {"role": "user", "content": "Check the service log."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "read_log", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "\n".join(entries)},
        {"role": "user", "content": f"Name the device in entry {number}."},
    ]


def read_stream(response, start, cancel):
    first = usage = None
    content, reasoning = [], []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        row = json.loads(data)
        if row.get("error"):
            raise RuntimeError(row["error"])
        usage = row.get("usage") or usage
        for choice in row.get("choices", []):
            delta = choice.get("delta", {})
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
            if first is None and (content[-1] or reasoning[-1]):
                first = time.monotonic() - start
                if cancel:
                    return {"disconnected_ms": first * 1000}
    if not usage or first is None or cancel:
        raise ValueError("the stream did not deliver the requested text and usage")
    output = json.dumps(["".join(content), "".join(reasoning)]).encode()
    return dict(prompt=usage["prompt_tokens"],
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                generated=usage["completion_tokens"], ttft_ms=1000 * first,
                elapsed_ms=1000 * (time.monotonic() - start),
                answer_sha256=hashlib.sha256(output).hexdigest())


def peak_rss(pid):
    """High-water mark for this server process. Never substitute the client's memory."""
    if os.name == "nt":
        try:
            import psutil
        except ImportError:
            return None
        try:
            return psutil.Process(pid).memory_info().peak_wset
        except psutil.Error:
            return None
    try:
        for line in pathlib.Path(f"/proc/{pid}/status").read_bytes().splitlines():
            if line.startswith(b"VmHWM:"):
                _, value, unit = line.split()
                return 1024 * int(value) if unit == b"kB" else None
    except OSError:
        pass
    return None


class Server:
    def __init__(self, args):
        self.args = args
        self.url = f"http://127.0.0.1:{args.port}"

    def open(self, path, body=None, timeout=900):
        request = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=timeout)

    def call(self, path, body=None, timeout=900):
        with self.open(path, body, timeout) as response:
            return json.loads(response.read() or b"{}")

    def snapshot(self):
        load = self.call("/v1/load")
        with self.open("/metrics") as response:
            transfers = {key: int(float(value)) for line in response.read().decode().splitlines()
                         if line.startswith("ninfer:context_transfer_bytes_total{")
                         for key, value in [line.split()[:2]]}
        return dict(occupancy=load["occupancy"], counters=load["counters"], transfers=transfers,
                    peak_rss_bytes=peak_rss(self.pid))

    def ask(self, messages, cancel=False):
        body = dict(model="forks", messages=messages, temperature=0, stream=True,
                    stream_options={"include_usage": True},
                    max_tokens=256 if cancel else self.args.max_tokens)
        start = time.monotonic()
        with self.open("/v1/chat/completions", body) as response:
            return read_stream(response, start, cancel)

    @contextlib.contextmanager
    def run(self, name):
        a = self.args
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", a.port)) == 0:
                raise RuntimeError(f"port {a.port} is in use")
        command = [str(a.server.resolve()), str(a.artifact.resolve()), "--host", "127.0.0.1",
                   "--port", str(a.port), "--model-id", "forks", "--max-concurrency",
                   str(a.agents), *a.server_args]
        if a.restart:
            command.extend(["--prefix-cache-file", str(a.output / "prefix.cache")])
        win = os.name == "nt"
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if win else 0
        log = a.output / (name + ".log")
        with log.open("w") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                       creationflags=flags)
            self.pid = process.pid
            try:
                deadline = time.monotonic() + 600
                while True:
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"server startup failed, see {log}")
                    try:
                        self.call("/health", timeout=2)
                        break
                    except OSError:
                        time.sleep(0.5)
                yield
            finally:
                if process.poll() is None:
                    process.send_signal(signal.CTRL_BREAK_EVENT if win else signal.SIGTERM)
                    try:
                        process.wait(timeout=300)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        raise
        if process.returncode:
            raise RuntimeError(f"server stopped with {process.returncode}, see {log}")


def replay(args):
    server = Server(args)
    with (args.output / "samples.jsonl").open("x", encoding="utf-8") as samples:
        def record(name, prompts, cancel=False):
            before = server.snapshot()
            if len(prompts) == 1:
                answers = [server.ask(prompts[0], cancel)]
            else:
                gate = threading.Barrier(len(prompts), timeout=30)

                def submit(prompt):
                    gate.wait()
                    return server.ask(prompt)

                with ThreadPoolExecutor(len(prompts)) as pool:
                    answers = list(pool.map(submit, prompts))
            after = server.snapshot()
            copies = {key: value - before["transfers"].get(key, 0)
                      for key, value in after["transfers"].items()}
            row = {"case": name, "before": before, "answers": answers, "after": after,
                   "transfer_bytes": copies}
            print(json.dumps(row), file=samples, flush=True)
            print(name, sum(r.get("cached", 0) for r in answers), flush=True)

        def one(name, prompt, cancel=False):
            record(name, [prompt], cancel)

        initial = trace(args.lines)
        with server.run("first"):
            one("warmup", [{"role": "user", "content": "Hello"}])
            server.call("/v1/cache/clear", {})
            one("cold", initial)
            history = initial.copy()
            for i in range(args.turns):
                # Fixed history keeps both builds on identical inputs after any answer change.
                history.extend([{"role": "assistant", "content": "Checked."},
                                {"role": "user", "content": f"Now check entry {i % args.lines + 1}."}])
                one(f"turn-{i}", history)
            for i in range(args.retries):
                one(f"retry-{i}", initial)
            for fraction in (0.9, 0.5, 0.1):
                at = int(fraction * args.lines)
                for number in (2, 3):
                    one(f"edit-{at}-{number}", trace(args.lines, number, at))
                one(f"return-{at}", initial)
            record("agents", [trace(args.lines, i + 1, seed=77) for i in range(args.agents)])
            one("disconnect", initial, cancel=True)
            one("after-disconnect", initial)
            for i in range(args.pressure):
                one(f"working-set-{i}", trace(args.lines, seed=100 + i))
                if i % 4 == 3:
                    one(f"hot-{i}", initial)
            if not args.restart:
                server.call("/v1/cache/clear", {})
                one("cold-control", initial)
                return
            one("before-restart", initial)
        cache = args.output / "prefix.cache"
        if not cache.is_file() or not cache.stat().st_size:
            raise RuntimeError("no prefix cache file at clean shutdown")
        with server.run("second"):
            one("restart", initial)
            server.call("/v1/cache/clear", {})
            one("cold-control", initial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lines", type=int, default=400)
    parser.add_argument("--turns", type=int, default=100)
    parser.add_argument("--retries", type=int, default=32)
    parser.add_argument("--agents", type=int, default=16)
    parser.add_argument("--pressure", type=int, default=16)
    parser.add_argument("--port", type=int, default=19276)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("server", type=pathlib.Path)
    parser.add_argument("artifact", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("server_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.lines < max(3, args.agents) or not 1 <= args.agents <= 64:
        parser.error("use 1..64 agents and at least one entry per agent and three entries")
    if min(args.turns, args.pressure, args.retries) < 0 or args.max_tokens < 1:
        parser.error("use positive output length and nonnegative replay counts")
    if any(flag.split("=")[0] in {"--port", "--host", "--model-id", "--max-concurrency",
                                  "--prefix-cache-file"} for flag in args.server_args):
        parser.error("the replay owns the server address, model ID, concurrency and cache file")
    args.output.mkdir(parents=True)
    (args.output / "run.json").write_text(json.dumps(vars(args), default=str), encoding="utf-8")
    replay(args)


if __name__ == "__main__":
    main()
