"""Check --keep-forks on a real model: two requests that continue one conversation.

forks: after one reply, two user messages each continue it. The second must resume after the first
prompt, and both replies must match a fresh server on which that message is the ordinary next turn.
evict: more forked chats than the host budget holds, then a third message to the same reply. In the
newest chats it must resume where the first two did, with the reply of an ordinary next turn; the
oldest must be read again, with the reply of a whole read. The images must stay within the budget.

Starts and stops its own loopback servers. Greedy, without drafting. Arguments after -- go to them.
"""

import argparse
import contextlib
import json
import pathlib
import random
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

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
QUESTIONS = [
    "Which device does the first entry name? Answer in one short sentence.",
    "Name one device that had a problem. Answer in one short sentence.",
    "Name one device and its room. Answer in one short sentence.",
]


def document(lines, seed):
    pick = random.Random(seed)
    return "\n".join(
        f"{n}. The {pick.choice(SUBJECTS)} in room {pick.randint(100, 999)} {pick.choice(EVENTS)}."
        for n in range(1, lines + 1)
    )


def first_turn(text):
    return [{"role": "user", "content": f"{text}\n\nSummarize these entries in one short sentence."}]


def branch(text, answer, question):
    reply = {"role": "assistant", "content": answer["content"]}
    if answer["reasoning"]:
        reply["reasoning_content"] = answer["reasoning"]
    return [*first_turn(text), reply, {"role": "user", "content": QUESTIONS[question]}]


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
        command = [str(self.args.server.resolve()), str(self.args.artifact.resolve())]
        command += ["--host", "127.0.0.1", "--port", str(self.args.port), "--model-id", "forks"]
        command += ["--spec", "none", "--lookup-ngram", "0", *self.args.server_args, *options]
        path = self.args.output_dir / f"{name}-server.log"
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
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def ask(self, messages):
        started = time.monotonic()
        result = self.call(
            "/v1/chat/completions",
            {
                "model": "forks",
                "messages": messages,
                "temperature": 0,
                "max_tokens": self.args.max_tokens,
            },
        )
        message = result["choices"][0]["message"]
        usage = result["usage"]
        return {
            "content": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or "",
            "prompt": usage["prompt_tokens"],
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "seconds": round(time.monotonic() - started, 3),
        }

    def clear(self):
        self.call("/v1/cache/clear", {})


def same(a, b):
    return a["content"] == b["content"] and a["reasoning"] == b["reasoning"]


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, passed, text):
        print("PASS" if passed else "FAIL", text, flush=True)
        self.failures += not passed


def forks(server, report, option):
    texts = [document(server.args.lines, f"fork {n} {server.args.seed}") for n in range(3)]
    chats = []
    with server.run("forks", option):
        for text in texts:
            answer = server.ask(first_turn(text))
            chats.append((answer, [server.ask(branch(text, answer, q)) for q in (0, 1)]))
            server.clear()
    fresh = []
    with server.run("forks-fresh", "--no-keep-forks"):
        for text, (answer, _) in zip(texts, chats):
            replies = []
            for question in (0, 1):
                server.clear()
                report.check(same(server.ask(first_turn(text)), answer), "the first reply repeats")
                replies.append(server.ask(branch(text, answer, question)))
            fresh.append(replies)
    for n, ((_, branches), replies) in enumerate(zip(chats, fresh)):
        for question, (got, want) in enumerate(zip(branches, replies)):
            name = f"document {n + 1}, branch {question + 1}"
            report.check(same(got, want), f"{name}: the reply of an ordinary next turn")
            report.check(
                got["cached"] >= want["cached"] > 0,
                f"{name}: reused {got['cached']} of {got['prompt']} tokens in {got['seconds']} s, "
                f"an ordinary next turn {want['cached']}",
            )
    return {"kept": chats, "fresh": fresh}


def evict(server, report, option):
    budget = server.args.budget_mib << 20
    texts = [document(server.args.lines, f"evict {n} {server.args.seed}") for n in range(server.args.chats)]
    oldest = [0, 1, 2]
    chats, again, fresh, held, used = [], {}, {}, [], 0

    def occupied():
        return server.call("/v1/load")["occupancy"]["host_kv_bytes"]

    with server.run("evict", option, "--host-kv-mib", str(server.args.budget_mib)):
        for text in texts:
            answer = server.ask(first_turn(text))
            chats.append((answer, [server.ask(branch(text, answer, q)) for q in (0, 1)]))
            held.append(occupied())
        used = max(held)
        # What a chat adds while the budget still has room says how many of the newest it holds.
        size = max(after - before for before, after in zip([0, *held], held))
        # With room for fewer than three, the store may refuse a new fork while the last ones are hot.
        if size <= 0 or budget // size < 3:
            raise SystemExit(
                f"evict: a chat takes up to {size >> 20} MiB and three must fit in {budget >> 20} MiB: "
                "raise --budget-mib or lower --lines"
            )
        # The oldest of them first: each request can save another image, which may evict it.
        newest = list(range(len(texts) - 3, len(texts)))
        for n in newest + oldest:
            again[n] = server.ask(branch(texts[n], chats[n][0], 2))
            used = max(used, occupied())
    # The server gives a prompt the tokens it sampled for an earlier reply, so the reference has to
    # sample the reply too. One sequence without host images forgets the state of a chat, not its
    # tokens, when another prompt comes between.
    with server.run("evict-fresh", "--no-keep-forks", "--host-kv-mib", "0", "--max-concurrency", "1"):
        for n in newest + oldest:
            report.check(same(server.ask(first_turn(texts[n])), chats[n][0]), "the first reply repeats")
            if n in oldest:
                server.ask([{"role": "user", "content": "Name a color."}])
            fresh[n] = server.ask(branch(texts[n], chats[n][0], 2))
    report.check(0 < used <= budget, f"images took at most {used >> 20} of {budget >> 20} MiB")
    resumed = sum(second["cached"] >= first["cached"] > 0 for _, (first, second) in chats)
    report.check(resumed == len(chats), f"{resumed} of {len(chats)} second messages resumed at the fork")
    for n in newest:
        got, want = again[n], fresh[n]
        report.check(
            got["cached"] >= want["cached"] > 0,
            f"chat {n + 1}: resumes at the fork ({got['cached']}, an ordinary next turn {want['cached']})",
        )
        report.check(same(got, want), f"chat {n + 1}: the reply of an ordinary next turn")
    for n in oldest:
        got, want = again[n], fresh[n]
        report.check(got["cached"] == 0, f"chat {n + 1}: read again ({got['cached']} reused)")
        report.check(
            want["cached"] == 0 and want["prompt"] == got["prompt"] and same(got, want),
            f"chat {n + 1}: the reply of a whole read of the same {got['prompt']} tokens",
        )
    return {"chats": chats, "again": again, "fresh": fresh, "held": held, "used": used, "budget": budget}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--server", type=pathlib.Path, required=True)
    parser.add_argument("--artifact", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--checks", nargs="+", choices=["forks", "evict"], default=["forks", "evict"])
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--lines", type=int, default=700, help="entries in a chat's document")
    parser.add_argument("--chats", type=int, default=16, help="chats of the eviction check")
    parser.add_argument("--budget-mib", type=int, default=1024, help="its --host-kv-mib")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--start-seconds", type=int, default=600)
    parser.add_argument("--seed", default=str(int(time.time())))
    parser.add_argument("--without", action="store_true", help="run with --no-keep-forks instead")
    parser.add_argument("server_args", nargs="*", help="more server options, after --")
    args = parser.parse_args()
    if args.chats < 6:
        parser.error("--chats must be at least 6: three that stay and three that go")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    server, report, results = Server(args), Report(), {"seed": args.seed}
    option = "--no-keep-forks" if args.without else "--keep-forks"
    for name in args.checks:
        results[name] = {"forks": forks, "evict": evict}[name](server, report, option)
        (args.output_dir / "results.json").write_text(json.dumps(results, indent=1))
    print(f"{report.failures} failed", flush=True)
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
