"""Find the objects the compiler cache lacks and share a large rest between runners.

`plan` builds the release targets, or with --all every target, with a compiler that always fails:
every cached object is restored, every other one stays missing. A small rest leaves the build to the
job that planned. A large one is divided by the objects' compile times and each part compiled by a
`shard` job, whose cache entries a last job then finds."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from build_telemetry import cached_only

SCRIPTS = Path(__file__).parent
# Compile times in seconds on hosted runners: of the release objects that take at least two minutes,
# per platform (object-weights.py), and of host units by source. A few attention units take 5 to 18
# minutes; in one shard they would set the whole build's time.
WEIGHTS = SCRIPTS / "object-weights.json"
HOST_WEIGHTS = json.loads((SCRIPTS / "host-weights.json").read_text())
HOST_SECONDS = sorted(HOST_WEIGHTS.values())[len(HOST_WEIGHTS) // 2]
CUDA_SECONDS = 45

RELEASE_TARGETS = ("ninfer", "ninfer-serve", "ninfer_bench", "ninfer-calibrate", "ninfer-perplexity",
                   "ninfer-ngram-profile")

# A shard sets its runner up, and the package job repeats what the planning job did: about 13 minutes
# that a division has to win. OWN_SECONDS is the longest rest the planning job compiles itself, in
# the weights' time over its compilers, SHARD_SECONDS a shard's share of a longer one. Hosted runners
# took 1.5 to 1.8 times that long in 14 of 20 shards of 27 December 2026 and up to 3.4 times in the
# others, all but one of CUDA 12.9.2 with its seven architectures.
OWN_SECONDS = 900
SHARD_SECONDS = 400
MOST_SHARDS = 8


def object_key(output):
    """The object's build-tree path without the platform's object suffix."""
    return output[:-len(".obj")] if output.endswith(".obj") else output[:-len(".o")]


def platform_weights(path=WEIGHTS):
    return json.loads(path.read_text())["windows" if os.name == "nt" else "linux"]


def object_seconds(output, weights):
    key = object_key(output)
    if key in weights:
        return weights[key]
    return (CUDA_SECONDS if key.endswith(".cu") else
            HOST_WEIGHTS.get(re.sub(r"CMakeFiles/[^/]+[.]dir/", "", key), HOST_SECONDS))


def divide(missing, jobs, weights, own=OWN_SECONDS, most=MOST_SHARDS):
    """The shards of `missing` for runners of `jobs` compilers, none where the planning job is the
    faster. An object goes, longest first, to the shard with the least work so far."""
    seconds = {output: object_seconds(output, weights) for output in missing}
    total = sum(seconds.values()) / jobs
    if total <= own:
        return []
    count = min(most, len(missing), -int(-total // SHARD_SECONDS))
    shards, loads = [[] for _ in range(count)], [0] * count
    for output in sorted(missing, key=lambda output: (-seconds[output], output)):
        least = loads.index(min(loads))
        shards[least].append(output)
        loads[least] += seconds[output]
    return shards


def release_commands(build, targets=RELEASE_TARGETS):
    """The compile database entries of the edges that `targets` need. `ninja -t compdb-targets`
    lists them only from Ninja 1.13; Debian 13 ships 1.12. The whole graph's database, kept to the
    commands `ninja -t commands` prints for the targets, is the same set on both."""
    needed = set(subprocess.check_output(
        ["ninja", "-C", str(build), "-t", "commands", *targets], text=True).splitlines())
    database = json.loads(subprocess.check_output(
        ["ninja", "-C", str(build), "-t", "compdb"], text=True))
    return [item for item in database if item.get("command") in needed]


def objects_of(outputs):
    outputs = {output.replace("\\", "/") for output in outputs}
    return {output for output in outputs if output.endswith((".o", ".obj"))}


def compiled_objects(build):
    """The objects the build tree holds, from its Ninja log, which names finished steps only."""
    log = build / ".ninja_log"
    lines = log.read_text().splitlines() if log.is_file() else []
    return objects_of(parts[3] for line in lines
                      if not line.startswith("#") and len(parts := line.split("\t")) > 3)


# A generator tool that a custom command runs compiles in every shard that needs the command's output.
GENERATOR_TOOLS = ("/ninfer_webui_embed.dir/",)


def foreign_objects(build, objects):
    """Objects the build compiled outside the shard. Ninja runs a target's custom command after
    every library the target links and starts the target's objects after the command, so a generated
    source in a library target makes a shard compile that whole closure."""
    return sorted(output for output in compiled_objects(build) - set(objects)
                  if not any(tool in output for tool in GENERATOR_TOOLS))


# A shard configures without the static CUDA libraries, so its graph lacks what only their link compiles.
PACKAGE_OBJECTS = ("/ninfer_cublas_absent.dir/",)


def plan(args):
    targets = ("all",) if args.all else RELEASE_TARGETS
    # Without the toolchain image FFmpeg is built inside the graph, and every object that includes its
    # headers waits for it: a cached one would look missing if FFmpeg's own configure failed first.
    if "\nbuild ninfer_ffmpeg_build:" in (args.build / "build.ninja").read_text():
        subprocess.run(["cmake", "--build", str(args.build), "-j", str(args.jobs),
                        "--target", "ninfer_ffmpeg_build"], check=True, stdout=subprocess.DEVNULL)
    # Its missing objects make this build fail; the next one compiles them, or finds nothing to do.
    subprocess.run(["cmake", "--build", str(args.build), "-j", str(max(4, args.jobs)),
                    "--target", *targets, "--", "-k", "0"],
                   env=cached_only(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wanted = objects_of(item["output"] for item in release_commands(args.build, targets))
    compiled = compiled_objects(args.build)
    if not wanted & compiled and len(wanted) > MOST_SHARDS:
        print("::warning::The cache holds none of the objects.", flush=True)
    missing = wanted - compiled
    weights = platform_weights()
    shards = divide({output for output in missing if not any(part in output for part in PACKAGE_OBJECTS)},
                    args.jobs, weights, args.own_seconds, args.most_shards) if args.divide else []
    seconds = sum(object_seconds(output, weights) for output in missing)
    print(f"{len(missing)} of {len(wanted)} objects are not cached, about {seconds} compiler-seconds: "
          + (f"{len(shards)} object jobs" if shards else "compiled here"), flush=True)
    for output in sorted(missing, key=lambda output: (-object_seconds(output, weights), output))[:12]:
        print(f"  {output}", flush=True)
    args.output.write_text(json.dumps(shards, indent=1) + "\n")
    if path := os.environ.get("GITHUB_OUTPUT"):
        indexes = json.dumps(list(range(len(shards)))) if shards else ""
        with open(path, "a") as output:
            output.write(f"count={len(shards)}\nshards={indexes}\n")


def shard(args):
    objects = json.loads(args.output.read_text())[args.shard]
    (args.build / "object-shard.json").write_text(json.dumps(objects, indent=2) + "\n")
    print(f"Compiling {len(objects)} objects in shard {args.shard + 1}", flush=True)
    # Keep commands below Windows' command-line limit. Ninja still builds each
    # object's generated dependencies through the original project graph.
    batches = [[]]
    length = 0
    for output in objects:
        if length + len(output) + 3 > 24000:
            batches.append([])
            length = 0
        batches[-1].append(output)
        length += len(output) + 3
    for batch in batches:
        subprocess.run(["cmake", "--build", str(args.build), "-j", str(args.jobs),
                        "--target", *batch], check=True)
    foreign = foreign_objects(args.build, objects)
    if foreign:
        raise SystemExit(f"The shard compiled {len(foreign)} objects of other shards, among them "
                         + ", ".join(foreign[:5]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "shard"))
    parser.add_argument("--build", type=Path, default=Path("build-release"))
    parser.add_argument("--jobs", type=int, required=True, help="compilers a runner starts")
    parser.add_argument("--output", type=Path, default=Path("object-shards.json"),
                        help="the shards' objects, which plan writes and shard reads")
    parser.add_argument("--divide", action="store_true",
                        help="plan: divide a large rest into shards, their number and indexes to GITHUB_OUTPUT")
    parser.add_argument("--all", action="store_true",
                        help="plan: every target of the build tree, as CI builds, not the release's")
    parser.add_argument("--own-seconds", type=int, default=OWN_SECONDS,
                        help="plan: the longest rest that is not divided")
    parser.add_argument("--most-shards", type=int, default=MOST_SHARDS)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    (plan if args.action == "plan" else shard)(args)


if __name__ == "__main__":
    main()
