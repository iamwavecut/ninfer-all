# Vendored orbitquant_stq

NInfer vendors OrbitQuant's C++ library for STQ weight tiles and RPBH rotations, version 1.1.0:

- upstream: <https://github.com/iamwavecut/OrbitQuant>, directory
  `native-kernels/orbitquant-packed-matmul/orbitquant_stq`
- commit: `22785cc0d3a6e57ff1d76e9c1c5a9e5ef1d19060`
- license: Apache-2.0; see `LICENSE`. `NOTICE` holds the MIT license of the format constants

The committed `include/` and `src/` directories are unchanged upstream files. The library's README,
tests, installation support and build file are omitted: `src/ops/linear/stq/sources.cmake` compiles
the sources NInfer uses with this project's CUDA runtime, architectures and options.
`NINFER_ORBITQUANT_STQ_DIR` names another copy of the library at configuration, for example a
checkout of the upstream directory.
