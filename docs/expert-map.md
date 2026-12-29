# Expert map

`--expert-map FILE` counts every routed expert's work while the server runs, in a file that another
process maps and reads: which experts of which layers a prompt or a reply uses, and whether the
device cache, a copy to the GPU or the CPU served them. `/stats` has the same counts summed over the
model. The map changes no result and no placement.

It needs `--expert-residency host` or `disk` and covers every family that has them: native Qwen MoE
models, Gemma 4, Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2, Mistral 5, and
[Flash-Next, Qwen4-35B-A3B and Edge0](#flash-next-qwen4-35b-a3b-and-edge0), whose expert caches are
their own.

On Linux, a file in `/dev/shm` stays in memory. On Windows, any local path does: the file is marked
temporary.

## The file

A header of 64 bytes, then `layers` x `experts` x 3 counts of 64 bits. Every number is unsigned and
in the host's byte order.

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 8 | `NINFXMAP`; written last, so a file without it is not ready |
| 8 | 4 | version: 1 |
| 12 | 4 | `layers`: the layers with routed experts that this device serves, in the delivery's order |
| 16 | 4 | `experts`: the experts of the widest layer that this device holds |
| 20 | 4 | the server's process ID |
| 24 | 8 | the calls counted |
| 32 | 4 | the device's place in the server's list, from 0 |
| 36 | 28 | reserved, 0 |
| 64 | | counts `[layer][expert][3]` |

The three counts of an expert are the token routes that the cache served, that the GPU served after
a miss, and that the CPU computed. A route is one token's use of one expert. Summed over the files
they are `hits`, the rest of `routes`, and `cpu_routes` of `experts` in `/stats`, prompts included.
The counts start over once, when the engine's own warm-up ends, and then only grow: they include the
short request that the server sends itself before it is ready. For a rate, read twice and subtract.
A reader can see some counts one call newer than others.

Each further device has a file of its own, `FILE.1`, `FILE.2` and so on. With `--tensor-parallel`
its experts count from the first one that device holds. With `--copies`, the copies after the first
add `.copy2`, `.copy3` to the name. A router's models must not share one path: name a file in each
model's own section.

Neither the map nor `/stats` counts the calls of a device that holds all of its experts and so skips
the delivery, as DeepSeek-V4.1 with `--tensor-parallel` may.

## Flash-Next, Qwen4-35B-A3B and Edge0

The map counts where these families' own caches count, so its sums are `hits` and `routes` of
`experts` in `/stats` here too, with what those leave out:

- **Host GGUF experts, long prompts**: of the chunks that run through the layers together, `/stats`
  and the map count the last. If the CPU computed misses of the others, `/stats` still adds those
  pairs to `cpu_routes`, and which of the last chunk's misses the CPU served is approximate in the
  map.
- **Host GGUF experts, MTP drafts**: draft steps that replay a CUDA Graph count no routes. `/stats`
  still adds the pairs that the CPU computed for them to `cpu_routes`, so `cpu_routes` can exceed the
  map's. In the MTP block, the last layer, which misses the CPU served is approximate while such
  steps run.
- **Disk experts, and host experts in row-scaled FP8**: a route is one call's need of an expert,
  however many of its tokens use it, and a prompt that reads whole layers ahead needs every expert of
  them. `cpu_routes` counts token pairs all the same, so it is not the map's sum.

An expert that `--expert-tail-skip` leaves out counts as served by the GPU after a miss.
`--expert-cache-mib 0` leaves GGUF host experts no cache to count in, and startup refuses the map
with it. Native host experts count without a cache too.

## Start and stop

Each start makes a new file and a clean stop removes it. A map that a killed server left is
replaced. Any other file at the path stays as it is. When the file cannot be made, the server says
so once and runs without a map. A link at the path is never followed. On Windows a map that a viewer
still has open can be neither replaced nor removed, so it stays after a clean stop.
