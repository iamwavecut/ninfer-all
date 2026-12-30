"""Check --interleave-prompts on a real model: short chats that arrive during a long prompt read.

One long prompt at t=0 and three short chats arriving at 5%, 45% and 85% of the long prompt's
first-token time (measured alone), on a fresh server per arm: with --interleave-prompts, without
it (stock), and the long prompt alone; plus an arm where the long prompt arrives while another
request is already decoding. Greedy, temperature 0.

With the option on, each short chat must reach its first token while the long prompt is still
reading, and the long reply must equal the one the prompt gets alone. With the option off, the
short chats wait out the long read, as stock does. The long prompt may finish later with the
option on, as it shares the engine with the short chats; by how much is reported.

Starts and stops its own loopback servers. Arguments after -- go to them. Needs a model whose
executor pauses between prompt layers (Mistral 5) beside an elastic expert cache
(--expert-residency host or disk, without --expert-cache-mib).
"""

import argparse
import contextlib
import json
import pathlib
import random
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

SUBJECTS = "pump fan router valve sensor battery printer antenna boiler lamp".split()
EVENTS = ["was replaced after a leak", "restarted twice during the night",
          "passed its yearly inspection", "reported a wrong temperature",
          "ran for nine days without a fault", "needs a new cable before winter"]
SHORT_AT = (1.0, 9.0, 17.0)
SHORT_FRACTIONS = (0.05, 0.45, 0.85)  # of the long prompt's first-token time, alone
QUESTIONS = ("Explain in one short sentence why the sky is blue.",
             "Explain in one short sentence why ice floats on water.",
             "Explain in one short sentence why the moon has phases.")


def document(chars, seed):
    pick = random.Random(seed)
    out, length, n = [], 0, 0
    while length < chars:
        n += 1
        line = (f"{n}. The {pick.choice(SUBJECTS)} in room {pick.randint(100, 999)} "
                f"{pick.choice(EVENTS)}.")
        out.append(line)
        length += len(line) + 1
    return "\n".join(out)


class Server:
    def __init__(self, args):
        self.args = args
        self.url = f"http://127.0.0.1:{args.port}"

    def call(self, path, body=None, timeout=900):
        request = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read() or b"{}")

    @contextlib.contextmanager
    def run(self, name, *options):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", self.args.port)) == 0:
                raise SystemExit(f"port {self.args.port} is in use")
        command = [str(self.args.server.resolve()), str(self.args.artifact.resolve()),
                   "--host", "127.0.0.1", "--port", str(self.args.port), "--model-id", "interleave",
                   "--max-concurrency", "2", "--max-context", "524288",
                   "--expert-residency", "host", *self.args.server_args, *options]
        path = self.args.output_dir / f"{name}-server.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + self.args.start_seconds
                while True:
                    if process.poll() is not None:
                        raise SystemExit(f"{name}: the server exited\n{path.read_text()[-3000:]}")
                    try:
                        self.call("/health", timeout=2)
                        break
                    except (OSError, urllib.error.URLError):
                        if time.monotonic() > deadline:
                            raise SystemExit(f"{name}: the server did not start") from None
                        time.sleep(0.5)
                yield self
            finally:
                process.terminate()
                try:
                    process.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def ask(self, messages, limit, t0, first_event=None):
        """One streamed request at temperature 0: its first token, its total and its text."""
        body = {"model": "interleave", "messages": messages, "max_tokens": limit,
                "temperature": 0, "stream": True}
        request = urllib.request.Request(self.url + "/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        sent = time.monotonic()
        first = None
        text = {"content": "", "reasoning_content": ""}
        with urllib.request.urlopen(request, timeout=900) as response:
            for raw in response:
                if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                    continue
                row = json.loads(raw[6:])
                if "error" in row:
                    raise RuntimeError(row["error"])
                for choice in row.get("choices", []):
                    delta = choice.get("delta") or {}
                    # Reasoning comes first: the first token is the first of either kind.
                    if delta.get("content") or delta.get("reasoning_content"):
                        if first is None:
                            first = time.monotonic()
                            if first_event is not None:
                                first_event.set()
                        for key in text:
                            text[key] += delta.get(key) or ""
        end = time.monotonic()
        if first is None:
            raise RuntimeError("no tokens came back")
        return {"at": round(sent - t0, 3), "ttft": first - sent, "total": end - sent, **text}


def same(a, b):
    return a["content"] == b["content"] and a["reasoning_content"] == b["reasoning_content"]


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, passed, text):
        print("PASS" if passed else "FAIL", text, flush=True)
        self.failures += not passed


def arm(server, name, n, doc, options, short_at=SHORT_AT):
    long = [{"role": "user", "content": doc +
             "Reply with the main topic of this log in one short sentence."}]
    got, errors = {}, []

    def send(key, messages, limit, at, t0):
        try:
            time.sleep(max(0, t0 + at - time.monotonic()))
            got[key] = server.ask(messages, limit, t0)
        except Exception as error:  # noqa: BLE001 - reported below
            errors.append(f"{key}: {type(error).__name__}: {error}")

    with server.run(f"interleave-{name}-{n}", *options):
        server.ask([{"role": "user", "content": "Say hello."}], 32, time.monotonic())
        t0 = time.monotonic()
        jobs = [threading.Thread(target=send, args=("long", long, 128, 0, t0))]
        if name != "alone":
            jobs += [threading.Thread(target=send, args=(f"short{i}", [{"role": "user", "content": q}],
                                                         200, at, t0))
                     for i, (at, q) in enumerate(zip(short_at, QUESTIONS))]
        for job in jobs:
            job.start()
        for job in jobs:
            job.join()
    print(name, n, {k: (round(v["ttft"], 2), round(v["total"], 2)) for k, v in sorted(got.items())},
          errors, flush=True)
    if errors:
        raise SystemExit(f"interleave {name} round {n} failed: {errors}")
    return got


def busy_arm(server, n, doc, options):
    """A long prompt arriving while another request is already decoding."""
    long = [{"role": "user", "content": doc +
             "Reply with the main topic of this log in one short sentence."}]
    got, errors = {}, []
    t0 = 0.0
    first = threading.Event()

    def chat():
        try:
            got["chat"] = server.ask(
                [{"role": "user", "content": "List ten household objects, one per line."}],
                300, t0, first_event=first)
        except Exception as error:  # noqa: BLE001 - reported below
            errors.append(f"chat: {type(error).__name__}: {error}")
            first.set()

    def long_request():
        try:
            # The other request is already decoding: wait for its first token.
            if not first.wait(timeout=120):
                raise RuntimeError("the decoding request never started")
            got["long"] = server.ask(long, 128, t0)
        except Exception as error:  # noqa: BLE001 - reported below
            errors.append(f"long: {type(error).__name__}: {error}")

    with server.run(f"interleave-busy-{n}", *options):
        server.ask([{"role": "user", "content": "Say hello."}], 32, time.monotonic())
        t0 = time.monotonic()
        jobs = [threading.Thread(target=chat), threading.Thread(target=long_request)]
        for job in jobs:
            job.start()
        for job in jobs:
            job.join()
    print("busy", n, {k: (round(v["ttft"], 2), round(v["total"], 2))
                      for k, v in sorted(got.items())}, errors, flush=True)
    if errors:
        raise SystemExit(f"interleave busy round {n} failed: {errors}")
    return got


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--server", type=pathlib.Path, required=True)
    parser.add_argument("--artifact", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--rounds", type=int, default=1, help="rounds of the three arms")
    parser.add_argument("--port", type=int, default=18083)
    parser.add_argument("--doc-chars", type=int, default=310000)
    parser.add_argument("--start-seconds", type=int, default=600)
    parser.add_argument("--seed", default=str(int(time.time())))
    parser.add_argument("server_args", nargs="*", help="more server options, after --")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    server, report, results = Server(args), Report(), {"seed": args.seed, "rounds": []}
    for n in range(args.rounds):
        doc = f"[round {n} {args.seed}]\n" + document(args.doc_chars, f"{args.seed} {n}")
        alone = arm(server, "alone", n, doc, ())
        # Arrivals follow this model's prefill speed, so every chat arrives before the long prompt
        # can have finished reading on a faster card too.
        scale = max(2.0, alone["long"]["ttft"])
        short_at = tuple(round(scale * f, 2) for f in SHORT_FRACTIONS)
        off = arm(server, "off", n, doc, (), short_at)
        on = arm(server, "on", n, doc, ("--interleave-prompts",), short_at)
        busy = busy_arm(server, n, doc, ("--interleave-prompts",))
        arms = {"off": off, "on": on, "alone": alone, "busy": busy, "short_at": short_at}
        results["rounds"].append(arms)
        (args.output_dir / "results.json").write_text(json.dumps(results, indent=1))
        shorts_off = [off[f"short{i}"]["ttft"] for i in range(3)]
        shorts_on = [on[f"short{i}"]["ttft"] for i in range(3)]
        report.check(same(on["long"], alone["long"]),
                     f"round {n + 1}: the long reply with interleaving equals the one alone")
        report.check(max(shorts_on) < 0.35 * off["short0"]["ttft"],
                     f"round {n + 1}: the short chats reach their first token while the long prompt "
                     f"reads: worst {max(shorts_on):.2f} s, stock {min(shorts_off):.2f} to "
                     f"{max(shorts_off):.2f} s (the first {off['short0']['ttft']:.2f} s) "
                     f"(arrivals {short_at})")
        early = [on[f"short{i}"]["at"] + on[f"short{i}"]["ttft"] < on["long"]["ttft"]
                 for i in range(3)]
        report.check(all(early) and all(on[f"short{i}"]["at"] < on["long"]["ttft"]
                                        for i in range(3)),
                     f"round {n + 1}: each short chat arrived and got its first token before the "
                     f"long prompt's first token ({on['long']['ttft']:.2f} s)")
        report.check(all(on[f"short{i}"]["at"] + on[f"short{i}"]["total"] < on["long"]["ttft"]
                         for i in (0, 1)),
                     f"round {n + 1}: the first two short chats also finished before the long "
                     f"prompt's first token")
        report.check(on["long"]["total"] < 1.5 * off["long"]["total"],
                     f"round {n + 1}: the long prompt finishes in {on['long']['total']:.1f} s "
                     f"with interleaving against {off['long']['total']:.1f} s without it")
        report.check(all(same(on[f"short{i}"], off[f"short{i}"]) for i in range(3)),
                     f"round {n + 1}: the short replies with interleaving equal the stock ones")
        report.check(same(busy["long"], alone["long"]) and
                     busy["long"]["at"] < busy["chat"]["at"] + busy["chat"]["total"] and
                     busy["chat"]["total"] < 0.35 * busy["long"]["ttft"],
                     f"round {n + 1}: a long prompt arriving while another request decodes gets "
                     f"the same reply, and that request still finishes quickly "
                     f"({busy['chat']['total']:.1f} s chat, {busy['long']['ttft']:.1f} s long)")
    print(f"{report.failures} failed", flush=True)
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
