# NInfer Persistent Storage Layouts

This reference records the persistent tensor layouts and resource encoding used by current
`.ninfer` artifacts, including alignment, byte order, padding, encoded-size rules, and logical
decode. Numeric semantics come from [`tensor-formats.md`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html); framing and object
ranges come from [`artifact-container.md`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html).

## 1. Registered identities

The storage registry contains exactly these identities:

| Identity | Kind | Compatible numeric formats | Logical shape | Object alignment |
|---|---|---|---|---:|
| `contiguous_le_v1` | tensor layout | `bf16`, `fp32`, `int32`, `fp16`, `uint16`, `int8` | rank `0..16` | 256 bytes |
| `row_split_k128_v1` | tensor layout | `q2_g64_fp16`, `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16`, `t2_g128_fp16`, `mxfp8` | rank 2 `[N,K]` | 256 bytes |
| `block_scale_k16_m128x4_v1` | tensor layout | `nvfp4` | rank 2 `[N,K]`, `N % 128 == 0`, `K % 64 == 0` | 256 bytes |
| `row_scale_v1` | tensor layout | `fp8_e4m3fn_row_bf16` | rank 2 `[N,K]` | 256 bytes |
| `row_interleaved_v1` | tensor layout | `fp8_e4m3fn_row_fp16` | rank 2 `[N,K]` | 256 bytes |
| `trellis_tiles_m16_v1` | tensor layout | `stq1_5_row_bf16`, `stq1_75_row_bf16`, `stq2_row_bf16`, `stq2_5_row_bf16`, `stq3_row_bf16`, `stq4_row_bf16`, `stq5_row_bf16` | rank 2 `[N,K]`, `N % 16 == 0`, `K % 16 == 0` (`K % 32 == 0` in `stq1_75_row_bf16`) | 256 bytes |
| `code_rows_v1` | tensor layout | `tcq1_row_fp16`, `tcq1_25_row_fp16`, `tcq1_5_row_fp16`, `tcq1_75_row_fp16`, `tcq2_row_fp16`, `nf3_g128_fp16`, `nf4_g128_fp16`, `nf5_g64_fp16` | rank 2 `[N,K]`, `K` whole trellises or scale groups, a row's codes whole 32-bit words | 256 bytes |
| `gguf_blocks_v1` | tensor layout | the thirty-one `gguf_*` formats | rank 2 `[N,K]`, `K % block_values == 0` | 256 bytes |
| `row_blocks_v1` | tensor layout | `bf16_c12_g256`, `bf16_c12_g320`, `fractional_q4_g256`, `fractional_q4_g256_mma` | rank 2 `[N,K]`, `K % block_values == 0` | 256 bytes |
| `column_tiles_m64_v1` | tensor layout | `gguf_mxfp4` | rank 2 `[N,K]`, `N % 64 == 0`, `K % 32 == 0` | 256 bytes |
| `raw_bytes_v1` | resource encoding | not applicable | nonempty byte string | 1 byte |

These format/layout pairs define the current codec support. Native consumer requirements are
covered separately in Section 10.

Object alignment applies to the object's payload-relative `offset` in the `.ninfer` JSON. Internal
plane offsets and padding belong to the selected layout. Inter-object padding belongs to the
container and is not included in an object's `bytes`.

The helper used below is:

```text
align_up(x, a) = ceil_div(x, a) * a
```

All formula inputs and intermediate results are nonnegative integers. The container implementation
must reject a shape or calculation that cannot be represented by its file-offset and size types.

## 2. `contiguous_le_v1`

### 2.1 Logical traversal

`contiguous_le_v1` stores direct logical words in C order: the last logical dimension varies
fastest. For shape `[D0, D1, ..., D(r-1)]`, coordinate `[i0, i1, ..., i(r-1)]` has linear index:

```text
index = (((i0 * D1 + i1) * D2 + i2) ... ) * D(r-1) + i(r-1)
```

A rank-zero shape `[]` contains one scalar word. For every other legal shape:

```text
elements = product(shape)
```

The layout performs no reshape, transpose, type conversion, or numerical canonicalization. Those
operations, when required, occur before layout encoding under the model-specific conversion recipe.

### 2.2 Word bytes

Words are serialized least-significant byte first:

| Format | Bytes per element | Stored word |
|---|---:|---|
| `bf16` | 2 | the exact 16-bit bfloat16 logical word, little-endian |
| `fp32` | 4 | the exact 32-bit IEEE-754 binary32 logical word, little-endian |
| `int32` | 4 | the exact 32-bit two's-complement logical word, little-endian |
| `fp16` | 2 | the exact 16-bit IEEE-754 binary16 logical word, little-endian |
| `uint16` | 2 | the exact 16-bit unsigned logical word, little-endian |

Signed zero, subnormal, infinity, NaN payload, and integer-word behavior are determined by the
numeric-format contract. The layout only preserves the word bits.

### 2.3 Encoded size

There is no internal prefix, stride table, per-row padding, or trailing padding:

```text
payload_bytes = elements * bytes_per_element(format)
```

The tensor object's JSON `bytes` must equal `payload_bytes` exactly.

## 3. `row_split_k128_v1`

### 3.1 Logical and physical geometry

The logical tensor is a positive rank-two matrix `[N,K]`. The format supplies code width `b` and
group size `G`:

| Format | `b` | `G` | Base bytes per group `B` | High bytes per group `H` |
|---|---:|---:|---:|---:|
| `q2_g64_fp16` | 2 | 64 | 16 | 0 |
| `q4_g64_fp16` | 4 | 64 | 32 | 0 |
| `q5_g64_fp16` | 5 | 64 | 32 | 8 |
| `q6_g64_fp16` | 6 | 64 | 32 | 16 |
| `q8_g32_fp16` | 8 | 32 | 32 | 0 |
| `t2_g128_fp16` | 2 | 128 | 32 | 0 |
| `mxfp8` | 8 | 32 | 32 | 0 |

The layout extends the last axis to a multiple of 128:

```text
K_pad              = align_up(K, 128)
groups_per_row     = K_pad / G
logical_groups     = ceil_div(K, G)
physical_group_cnt = N * groups_per_row
```

`K_pad` is physical geometry and is not added to the JSON `shape`. Because every registered group
size divides 128, `groups_per_row` is integral.

For the final partially logical group, lanes whose column is at least `K` have signed code zero. Its
scale remains the scale of the logical group defined by the numeric-format contract. Any complete
physical group after `logical_groups` has scale word `0x0000` and all codes zero. Physical padding
therefore cannot change a decoded logical value.

### 3.2 Payload planes

The payload contains three conceptual planes in this order:

```text
base-code plane
zero padding to a 256-byte boundary
optional high-bit plane
zero padding to a 256-byte boundary
binary16 scale plane
```

Q2, Q4, Q8 and T2 have no high-bit bytes. They still place the scale plane at the first 256-byte boundary
after the base-code plane. There is no padding after the scale plane inside the object. `mxfp8`
has no high-bit bytes either; its base plane holds the E4M3FN code bytes and its scale plane one
E8M0 byte per group instead of a binary16 word (a padding group's byte is 127, its codes zero).

Within every plane, traversal order is:

```text
row 0 group 0, row 0 group 1, ..., row 1 group 0, ...
```

Bytes belonging to one group are adjacent.

### 3.3 Base-code plane

For Q4, Q5, and Q6, let `q[i]` be lane `i`'s signed code and let:

```text
u[i] = q[i] modulo 2^b
```

be its unsigned `b`-bit two's-complement word. Each consecutive lane pair occupies one base byte:

```text
base[j] = (u[2*j] & 0x0f) | ((u[2*j + 1] & 0x0f) << 4)
```

Thus the even lane is in the low nibble and the odd lane is in the high nibble. Every G64 group
occupies 32 base bytes.

For Q8, each lane occupies one byte containing its exact 8-bit two's-complement word. Lane `i`
occupies byte `i`, so every G32 group occupies 32 base bytes. The numeric-format restriction that
excludes code `-128` remains in force.

For T2, four consecutive lanes share one byte, lowest lane in the lowest bits:

```text
base[j] = u[4*j] | (u[4*j + 1] << 2) | (u[4*j + 2] << 4) | (u[4*j + 3] << 6)
```

with `u[i] = q[i] modulo 4`, so every G128 group occupies 32 base bytes and T2 has no high-bit
plane.

Q2 uses the same quartet bit order as T2, with `u[i] = q[i] + 1` instead of two's complement.
Each G64 group occupies 16 bytes. Logical padding has integer code zero, hence stored word
`0b01` and a full padding byte `0x55`; wholly physical groups also have positive-zero scales.

The complete base plane is the concatenation of these per-group byte sequences in plane traversal
order.

### 3.4 High-bit plane

Only Q5 and Q6 have a high-bit plane. For each lane:

```text
high[i] = (u[i] >> 4) & ((1 << (b - 4)) - 1)
```

The high-bit stream is lane-major. Within one lane, bit 4 is emitted first, followed by bit 5 for
Q6. Stream bit `t` is stored in bit `(t mod 8)` of byte `floor(t / 8)`; bit zero is therefore the
first bit of every byte.

Equivalently:

- Q5 byte 0 contains the high bit of lanes 0 through 7 in byte bits 0 through 7;
- Q6 byte 0 contains lane 0 bits 4 and 5 in byte bits 0 and 1, lane 1 bits 4 and 5 in byte bits 2
  and 3, and so on.

One Q5 G64 group occupies 8 high bytes. One Q6 G64 group occupies 16 high bytes.

### 3.5 Scale plane

Every physical group owns one 16-bit scale word. Scale words follow the same row/group traversal as
the code planes and are stored little-endian:

```text
scale_index(row, group) = row * groups_per_row + group
```

For a logical group, the word is exactly the binary16 multiplier defined by its numeric format. The
padding rule in Section 3.1 defines the scale words for wholly physical groups.

### 3.6 Plane offsets and encoded size

Let:

```text
base_bytes  = N * groups_per_row * B
high_bytes  = N * groups_per_row * H
scale_bytes = N * groups_per_row * 2

base_offset  = 0
high_offset  = align_up(base_bytes, 256)
scale_offset = high_offset + align_up(high_bytes, 256)

payload_bytes = scale_offset + scale_bytes
```

The byte ranges are:

```text
base  = [base_offset,  base_offset  + base_bytes)
high  = [high_offset,  high_offset  + high_bytes)
scale = [scale_offset, scale_offset + scale_bytes)
```

When `H = 0`, `high_bytes = 0` and `scale_offset = high_offset`. Bytes between the end of the base
plane and `high_offset`, and between the end of a nonempty high plane and `scale_offset`, are zero.

The tensor object's JSON `bytes` must equal `payload_bytes`; it does not include the gap needed to
align the following object.

For example, a Q5 tensor with shape `[2,130]` has `K_pad=256`, four groups per row,
`base_bytes=256`, `high_bytes=64`, `scale_bytes=16`, `high_offset=256`, `scale_offset=512`, and
`payload_bytes=528`.

### 3.7 Row views and row slices

Row addressability is an intrinsic property of this layout. Define:

```text
base_row_bytes  = groups_per_row * B
high_row_bytes  = groups_per_row * H
scale_row_bytes = groups_per_row * 2
```

A non-owning logical view of consecutive rows `[row_begin, row_begin + row_count)` uses:

```text
base_view  = base_offset  + row_begin * base_row_bytes
high_view  = high_offset  + row_begin * high_row_bytes   # absent when H = 0
scale_view = scale_offset + row_begin * scale_row_bytes
```

and spans `row_count * base_row_bytes`, `row_count * high_row_bytes`, and
`row_count * scale_row_bytes` in the respective planes. Its logical shape is `[row_count,K]` and it
retains the parent object's `K_pad` and `groups_per_row`. A row view is therefore three plane spans,
not one assumed-contiguous payload range.

If those rows are materialized as a standalone payload, their three row spans are concatenated in
the same plane order, with the plane offsets and zero padding recomputed from Section 3.6 using
`N=row_count`. This produces another valid `row_split_k128_v1` tensor without decoding or repacking
individual codes.

## 4. `block_scale_k16_m128x4_v1`

This layout stores only rank-two `nvfp4` matrices `[N,K]` satisfying:

```text
N > 0
K > 0
N % 128 == 0
K % 64 == 0
```

It adds no logical padding. Let:

```text
code_plane_bytes      = N * K / 2
scale_plane_offset    = align_up(code_plane_bytes, 256)
scale_plane_bytes     = N * K / 16
weight_divisor_offset = scale_plane_offset + scale_plane_bytes
payload_bytes         = weight_divisor_offset + 4 * divisors
```

`divisors` is the tensor object's member of that name, one for a plane quantized as a single
matrix. A plane stacked from several separately quantized source matrices holds one divisor per
source, in the order the sources are stacked; each covers `N / divisors` consecutive rows, and that
share is a whole number of 128-row scale tiles.

The payload is a row-major E2M1 packed-code plane, zero padding to `scale_plane_offset`, a
swizzled E4M3FN scale plane, and `divisors` little-endian FP32 weight-divisor words. Within each packed code
byte, the low nibble is the smaller K coordinate and the high nibble is the next coordinate.

For logical row `n`, scale-group coordinate `g=floor(k/16)`, and `K_tiles=K/64`, define:

```text
row_tile   = floor(n / 128)
row_inner  = n % 128
scale_tile = floor(g / 4)
scale_lane = g % 4
```

The scale word's byte offset within the scale plane is:

```text
(row_tile * K_tiles + scale_tile) * 512
+ (row_inner % 32) * 16
+ floor(row_inner / 32) * 4
+ scale_lane
```

Layout decoding must recover the original packed E2M1 words, natural `[N,K/16]` E4M3FN scale-word
matrix, and exact divisor words. It never decodes and re-encodes either floating-point format.

## 5. `row_scale_v1`

`row_scale_v1` stores only rank-two `fp8_e4m3fn_row_bf16` matrices `[N,K]` with positive
dimensions. It adds no logical or physical matrix padding. Let:

```text
code_plane_bytes   = N * K
scale_plane_offset = align_up(code_plane_bytes, 256)
scale_plane_bytes  = N * 2
payload_bytes      = scale_plane_offset + scale_plane_bytes
```

The payload begins with one row-major E4M3FN byte per logical weight. Coordinate `[n,k]` is stored
at code-plane offset `n * K + k`. Zero bytes fill the interval from `code_plane_bytes` to
`scale_plane_offset`.

The scale plane contains one little-endian BF16 word per logical row in increasing `n` order. Scale
word `n` begins at `scale_plane_offset + 2 * n`. The layout neither converts the BF16 multiplier nor
combines it with its E4M3FN row. Code and scale validity and represented-weight reconstruction are
defined by `fp8_e4m3fn_row_bf16` in [`tensor-formats.md`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html).

A logical row view consists of its `K` consecutive code bytes and its one BF16 scale word; those two
spans are not one assumed-contiguous payload range. A standalone consecutive slice or row gather is
encoded by concatenating the selected code rows, recomputing the scale-plane alignment for the new
row count, and appending the selected scale words in the same row order. It does not decode or
requantize either plane.

### 5.1 `row_interleaved_v1`

This layout stores only `fp8_e4m3fn_row_fp16` matrices `[N,K]`. Each row contains its `K`
E4M3FN bytes followed immediately by its two little-endian binary16 scale bytes. Thus
`row_bytes = K + 2`, `payload_bytes = N * (K + 2)`, and row `n` starts at `n * row_bytes`.
There is no padding between rows. Object alignment remains 256 bytes; an artifact part boundary
may split a row. A row slice or gather copies complete row records without requantization.
For the Flash-Next table `K=160`, each record is 162 bytes; for Qwen4-35B-A3B's `K=128`, 130.

### 5.2 `trellis_tiles_m16_v1`

This layout stores STQ tiles as an OrbitQuant package does. Tiles are in output-major order
`[n / 16][k / 16]`, each of `32 * bits` bytes (48 at 1.5 bits, 56 at 1.75, 80 at 2.5), so 16
consecutive rows are one span:

```text
row_bytes          = K * bits / 8
code_plane_bytes   = N * row_bytes
scale_plane_offset = align_up(code_plane_bytes, 256)
payload_bytes      = scale_plane_offset + 2 * N
```

Rows `16 m .. 16 m + 15` start at `16 * m * row_bytes`. Zero bytes fill the interval up to the scale
plane, which holds one little-endian BF16 norm per row. `row_bytes` is a row's share of its tiles, not
the place of its weights: a row slice, gather or rank piece takes whole 16-row tiles and their norms,
and all `K` columns.
[`stq*_row_bf16`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#39-stq-trellis-tiles) defines the values.

### 5.3 `code_rows_v1`

The rows' codes one after the other, then their scales. `bits` is the format's code width: 1 to 2 for
`tcq*_row_fp16`, 3, 4 or 5 for `nf*`; `S` is the number of scales a row: 1 for `tcq*_row_fp16`, `K / 128`
for `nf3_g128_fp16` and `nf4_g128_fp16`, `K / 64` for `nf5_g64_fp16`.

```text
row_bytes          = K * bits / 8
code_plane_bytes   = N * row_bytes
scale_plane_offset = align_up(code_plane_bytes, 256)
payload_bytes      = scale_plane_offset + 2 * N * S
```

Zero bytes fill the interval between the planes. The scales are little-endian binary16 words, `S` a row.
A row slice, gather or rank piece copies whole rows of both planes.
[Trellis and centroid rows](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#310-trellis-and-centroid-rows) defines the values.

## 6. `gguf_blocks_v1`

The payload is the matrix's rows in order, each row its `K / block_values` blocks in order, every
block the bytes a GGUF file stores for it:

```text
row_bytes     = (K / block_values) * block_bytes
payload_bytes = N * row_bytes
```

There is no padding, plane split or reordering, so a row, a consecutive slice or a row gather is a
copy of whole `row_bytes` spans, and an imported tensor's payload equals the GGUF tensor data
(after any row permutation the recipe records, such as llama.cpp's tiled GDN value heads).
Blocks carry their own scales; the layout adds none.

### 6.1 `column_tiles_m64_v1`

The same MXFP4 blocks for a product that skips columns whose inputs are zero: the codes of a column
lie together instead of those of a row. The rows are cut into tiles of 64. A tile has the bytes
its 64 rows have in `gguf_blocks_v1` and starts at the same offset, so the payload keeps its size
and a slice of whole tiles is one span. Within a tile, each 32 columns take 1,088 bytes, in column
order:

| Bytes | Content |
|---|---|
| `0 .. 63` | the 64 rows' E8M0 scale bytes, in row order |
| `64 + 32 c .. 95 + 32 c` | the codes of column `c` (`0 .. 31`): byte `4 g + i` (`g` in `0 .. 7`, `i` in `0 .. 3`) has row `8 g + i` in its low nibble and row `8 g + 4 + i` in its high one |

```text
tile_bytes    = 64 * (K / 32) * 17
payload_bytes = (N / 64) * tile_bytes
```

There is no padding. The layout has no stored row, so it gives no row view; a selection takes whole
tiles. [`column_tiles.py`](../../tools/artifact/codecs/column_tiles.py) converts both ways. An
engine without the layout refuses the artifact by its name, and the binder refuses an object in it
to every model that has not asked for it (`Binder::read_column_tiles`).
[Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-columns) stores its experts' second matrix so.

## 7. `row_blocks_v1`

The payload is the matrix's rows in order, each row its `K / block_values` blocks in order, without
padding. For [fractional Q4](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#38-fractional-q4),
a block holds 256 codes in 128 bytes, even columns in the low nibble, then the FP16 scale at
byte 128 and FP16 offset at byte 130, both little-endian.
The plain format stores pairs in column order. The MMA format transposes each 4 × 4 array
of 16 consecutive code bytes. Within the array, logical byte `i` is at `4 * (i % 4) + i / 4`
with integer division, so one word holds the four pairs a lane of a 32-column tile reads.
The payload has `N * (K / 256) * 132` bytes in both.

For coded BF16, a block holds `G = block_values` BF16 words (256 or 320) in `3 * G / 2 + 16` bytes, 400 or
496:

| Bytes | Content |
|---|---|
| `0 .. G-1` | the words' low bytes, in order |
| `G .. 3G/2-1` | the words' 4-bit codes, eight words in four bytes: word `e` of the eight takes byte `e % 4`, its low half for `e < 4` and its high half from 4 on |
| `3G/2 .. 3G/2+15` | eight little-endian 16-bit words: the block's base in bits 0-7 and its exception count `C <= 7` in bits 8-15, then `C` exceptions, the rest zero |

```text
row_bytes     = (K / G) * (3 * G / 2 + 16)
payload_bytes = N * row_bytes
```

[`bf16_c12_*`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#37-coded-bf16) defines what the codes, the base and the exceptions
mean. A row, a consecutive slice or a row gather is a copy of whole `row_bytes` spans.

## 8. `raw_bytes_v1`

`raw_bytes_v1` is a resource encoding, not a tensor layout. Its enclosing object payload is
the resource byte string itself:

```text
payload_bytes = resource_length
alignment     = 1
```

It has no embedded length, header, terminator, filename, character encoding, compression, or
trailing padding. The resource object's JSON `bytes` is its exact nonzero length, and a reader
returns the complete span unchanged. A model contract assigns a resource name and interprets those
bytes; the common encoding does not infer that meaning from the name.

## 9. Decode boundary

Layout decoding yields only persistent logical words:

- `contiguous_le_v1` yields the direct words in logical coordinate order;
- `row_split_k128_v1` yields the grouped signed codes and binary16 scales for logical columns
  `0..K-1`, discarding physical columns `K..K_pad-1`;
- `block_scale_k16_m128x4_v1` yields the packed E2M1 words, natural E4M3FN group-scale words, and
  FP32 weight divisor of each stacked source matrix;
- `row_scale_v1` yields the natural row-major E4M3FN code words and one BF16 multiplier per logical
  row;
- `row_interleaved_v1` yields each row's E4M3FN codes and binary16 multiplier;
- `trellis_tiles_m16_v1` yields the tiles of each 16 rows and one BF16 norm per row;
- `gguf_blocks_v1` yields the ggml blocks of each row, unchanged;
- `column_tiles_m64_v1` yields the same MXFP4 scales and codes as `gguf_blocks_v1`;
- `row_blocks_v1` yields the BF16 words of each row;
- `raw_bytes_v1` yields the enclosing resource bytes.

Dequantized values follow the reconstruction rule in `tensor-formats.md`. This document does
not select a quantization encoder, output dtype, accumulation dtype, kernel, runtime device layout,
or model consumer.

## 10. Logical views and native operands

Bindings address C-order logical element ranges of a parent object. The parent retains its full
geometry and backing allocation, so a view can locate code and scale planes using the original
matrix dimensions. Materialization uploads each required parent once and binds non-owning views.

[`weight_view.cpp`](../../src/core/weight_view.cpp) provides plane addressing and the bridge to
native operands. Direct tensors can use a contiguous element range. Grouped integer matrices can
use consecutive complete rows with unchanged K, using independent code, high-bit and scale pointers.

The current native `Weight` bridge requires a complete parent for FP8 and NVFP4. Their consumers
use the complete matrix geometry for plane addressing; a row slice cannot be passed as though its
payload were a newly packed smaller matrix. Adjacent logical projections can still share one
parent: when the chosen fused implementation consumes their complete union, it receives that
parent as one native weight.

Offline codecs can produce a standalone slice with its own plane offsets. The loader does not
perform that transformation. An execution implementation that accepts additional view forms must
consume the original parent geometry correctly.
