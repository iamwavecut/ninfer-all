#!/usr/bin/env python3
"""One row of the published speed tables: four greedy requests, one at a time.

The lengths are InferenceX's fixed sequences (1K in and 1K out, 1K and 8K, 8K and 1K) and a long
prompt of 64,000 tokens. The prompts are real text, since drafts depend on what is written. See
docs/performance/methodology.md#published-speeds.
"""

import argparse
import hashlib
import json
import pathlib
import time
import urllib.error
import urllib.request

DOCUMENTS = (
    "docs/maintainer/op-development.md",
    "docs/memory.md",
    "docs/maintainer/engine-architecture.md",
    "docs/maintainer/resource-scheduling-and-context-cache.md",
    "docs/maintainer/paged-kv-cache.md",
    "docs/flash-execution.md",
    "docs/serving.md",
    "docs/cli.md",
    "docs/maintainer/build-system.md",
    "docs/maintainer/pipeline-stages.md",
    "docs/maintainer/tensor-parallelism.md",
    "docs/deepseek-execution.md",
)
SOURCE = "scripts/check-include-boundaries.py"
GUIDE = (
    "Write a complete guide of about 6,000 words on this subject for a reader who is new to it. "
    "Explain every term, work through examples with numbers and end with a list of common mistakes."
)
SUMMARY = "Summarize the documents above in about 700 words, in your own words."
TESTS = "Write a pytest suite for this module, then a refactored version of the module."


class Client:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        with urllib.request.urlopen(self.url + "/v1/models") as reply:
            self.model = json.load(reply)["data"][0]["id"]

    def ask(self, prompt: str, max_tokens: int) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        request = urllib.request.Request(
            self.url + "/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        text, usage, finish, first, last = [], {}, None, None, None
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=7200) as reply:
            for raw in reply:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta", {})
                    piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                    if piece:
                        last = time.perf_counter()
                        first = first or last
                        text.append(piece)
        answer = "".join(text)
        first = first or time.perf_counter()
        seconds = (last or first) - first
        tokens = usage["completion_tokens"]
        return {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": tokens,
            "first_token_seconds": first - start,
            "decode_tokens_per_second": (tokens - 1) / seconds if seconds else 0.0,
            "finish": finish,
            "answer_md5": hashlib.md5(answer.encode()).hexdigest(),
            "answer": answer,
        }


def fitted(client: Client, name: str, text: str, task: str, tokens: int) -> str:
    """The prompt whose document is cut to `tokens` input tokens. Its first line differs from every
    other prompt's, so no probe leaves a prefix that the measured request could reuse."""

    def prompt(label: str, piece: str) -> str:
        return f"[{name}, {label}]\n\n{piece}\n\n{task}"

    def count(label: str, piece: str) -> int:
        return client.ask(prompt(label, piece), 1)["input_tokens"]

    # The token density changes along a text, so after two short probes one of the estimated length
    # corrects the estimate. A prompt beyond the context is refused before it runs, then shortened.
    small, large = 1000, 3000
    low = count("probe", text[:small])
    density = (count("second probe", text[:large]) - low) / (large - small)
    rest = low - small * density
    characters = (tokens - rest) / density
    while True:
        characters = min(len(text), int(characters))
        try:
            density = (count(f"fit {characters}", text[:characters]) - rest) / characters
            break
        except urllib.error.HTTPError as error:
            if error.code != 400 or characters < large:
                raise
            characters *= 0.95
    characters = (tokens - rest) / density
    if characters > len(text):
        raise SystemExit(f"{name}: the text has {len(text)} characters, {characters:.0f} needed")
    return prompt("request", text[:int(characters)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", help="address of a running ninfer-serve, such as http://localhost:8080")
    parser.add_argument("name", help="label of the row")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).parents[2],
                        help="a checkout of the release's tag, whose documents are the prompts")
    parser.add_argument("--output", type=pathlib.Path, help="append the results with answers as JSON")
    arguments = parser.parse_args()

    documents = [(arguments.root / name).read_text(encoding="utf-8") for name in DOCUMENTS]
    everything = "\n\n".join(documents)
    memory = documents[DOCUMENTS.index("docs/memory.md")]
    serving = "\n\n".join(documents[DOCUMENTS.index("docs/serving.md"):])
    source = (arguments.root / SOURCE).read_text(encoding="utf-8")

    client = Client(arguments.url)
    client.ask("Count from 1 to 30.", 64)
    rows = {}
    for name, text, task, tokens, answer in (
        ("1K/1K", source, TESTS, 1024, 1024),
        ("1K/8K", memory, GUIDE, 1024, 8192),
        ("8K/1K", serving, SUMMARY, 8192, 1024),
        ("64K/1K", everything, SUMMARY, 64000, 1024),
    ):
        rows[name] = client.ask(fitted(client, name, text, task, tokens), answer)
        row = rows[name]
        print(f"ROW {arguments.name} {name}: {row['input_tokens']} in, first token "
              f"{row['first_token_seconds']:.2f} s; {row['output_tokens']} out at "
              f"{row['decode_tokens_per_second']:.1f} tok/s; {row['finish']} "
              f"{row['answer_md5'][:6]}", flush=True)
    if arguments.output:
        with arguments.output.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"name": arguments.name, "requests": rows}) + "\n")


if __name__ == "__main__":
    main()
