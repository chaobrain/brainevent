# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.1] - 2026-12-13

A patch release with one fix. On a plain `pip install brainevent`, without
numba, event ops on CPU run with their pure-JAX `jax_raw` kernel where the
primitive has one, instead of failing at lowering (#285).

**Requirements:** unchanged from 0.5.0: Python ≥ 3.12, `jax` ≥ 0.9.0
(validated through 0.12.x), `brainunit` ≥ 0.0.8, `numpy` ≥ 2.0.

### Fixed

- Event ops on CPU run when numba is not installed (#285). numba is only in
  the `cpu` extra, so on a plain `pip install brainevent` a primitive whose
  default CPU backend is `numba` now lowers with its `jax_raw` kernel and
  warns once how to install numba (`pip install brainevent[cpu]`). An
  explicit `backend='numba'`, per call or through
  `brainevent.config.set_backend`, still raises.

## [0.5.0] - 2026-12-13

A minor release with breaking changes: `HybridConfig` and the non-layout
delay delivery are removed (see Removed). The CSR, TCSR, SDDMM and delay code
moves into functional subpackages, with one explicit scheduler configuration
(`CSRConfig`) in place of `HybridConfig`. Event weight gradients now follow
the event type alone. Numba CPU kernels run from a compiled entry after their
first call, and CSR delay layouts take narrow indices and a per-row column
offset.

**Requirements:** unchanged from 0.4.2: Python ≥ 3.12, `jax` ≥ 0.9.0
(validated through 0.12.x), `brainunit` ≥ 0.0.8, `numpy` ≥ 2.0.

### Added

- `CSRConfig` describes the CSR hybrid scheduler; pass
  `config=` to the CSR, CSC and `FixedNumPer*` constructors.
  `load_csr_config` and `save_csr_config` read and persist per-device
  tuning; `init_csr_config` measures it. Configs are hashable and compare
  equal when their schedulers are equal (benchmark records are ignored).
  Its four MV fields are flat, and five keyword-only MM policies control
  chunk selection. `to_dict` / `from_dict` serialize these nine fields,
  defaulting missing MM fields when reading older configurations.
- `XLACustomKernel.resolve_backend(platform, requested=None)` reports the
  backend a primitive would lower with, without warnings or errors
  (`None` when lowering would fail).
- `TCSR.sort_permutation`: the row-local stable permutation applied at
  construction (`tcsr.indices == source.indices[p]`), for realigning
  external per-edge arrays such as delays or edge state. `None` when no edge
  moved.
- `BRAINEVENT_FFI_EXIT_TIMEOUT` (seconds, default 30) bounds how long
  interpreter exit waits for in-flight Numba FFI callbacks, then warns
  instead of hanging.
- `csr_delay_deliver_layout` accepts `uint8` and `uint16` column indices
  and delays of any integer dtype on every backend (`cuda_raw`, `numba`,
  `jax_raw`), with the result of `int32` arrays (#271).
- `CSRDelayLayout` takes an optional per-row column offset
  (`col_offset=`, `int32`, shape `(n_pre,)`): an edge of row `i` targets
  column `col_offset[i] + indices[e]`. A block-diagonal layout can then keep
  each block's column indices `uint8` or `uint16` while `n_post` spans all
  blocks. The offset is a pytree leaf, kept by `with_data`, and read by every
  backend and by the JVP and transpose rules; `build` does not set it (#274).
  Without an offset the primitive takes no `col_offset` operand, so its
  programs (jaxpr and custom calls) are the ones built before (#276).

### Changed

- `CSRDelayLayout.build` stores `indices` and `delays` in the narrowest of
  `uint8`, `uint16` and `int32` that holds `[0, n_post)` and `[0, n_slots)`:
  one or two bytes per edge each instead of four for up to 65536 columns or
  slots (#271).
- CSR scheduling uses one immutable `CSRConfig` for MV and hybrid MM.
  The separate `MVSchedule` and private plan/record/auxiliary classes are
  removed; `config.mv.field` becomes `config.field`. `config.mm_plan(...)`
  returns a fresh seven-field dictionary, and benchmark records use dictionaries.
  The default formulas, fixed MM geometry, dynamic mask lifetime and TCSR
  tile algorithm are unchanged. Policy fields participate in JIT identity;
  benchmark diagnostics do not.
- **Event weight gradients follow the event type.** Binary events
  (`BinaryArray`, raw bool, `weighted=False`) differentiate the weights with
  the activity mask; `WeightedArray` (`weighted=True`) uses the event
  values. Each is the exact derivative of its forward, so forward- and
  reverse-mode agree. TCSR's `backward_algorithm` option is removed (see
  Removed).
- `TCSR` is a `CSR` subclass. Its constructor stably sorts each row by
  column, and `.T` / `.T.T` return CSC / CSR. Tile geometry is built per
  batch width on the first eager product with that width, and only when the
  backend can reach CUDA. Construction builds no tiles (it used to build
  about 4.8 GiB per direction at 100k × 100k, 1% density). Inside
  `jax.jit`, a width that was not prepared uses the parent CSR path with a
  one-time `PerformanceWarning`. Call
  `prepare_binary_mm(batch, transpose=..., dtype=...)` or run one eager
  product to keep the tiled kernel. Tiles need compute capability 6.0+.
  Factory argument names are `csr`, `csc` and `mat`; `source` and
  `binary_backend` remain aliases.
- CSR hybrid MV/MM in float16/bfloat16 accumulate every edge in float32 and
  round once. bfloat16 sums used to saturate at 256. The raw hybrid FFI
  output is float32 (float64 for float64 weights).
- The CUDA hybrid scatter MM (`binary_csrmm` / `binary_csrmm_indexed` with
  `transpose=True`) is a batched kernel planned when the call is lowered,
  from static shapes (rows, columns, stored edges, batch, value dtype, event
  mode) and the smallest L2 cache among the target GPUs. CSR/CSC construction
  automatically builds a packed long-row mask, carried as a dynamic pytree
  leaf and shared by weight-only updates and transpose views. Mirror layouts
  carry their own mask, including the FixedNum indexed path. Raw event MV/MM
  interfaces accept optional `long_mask=`; omitted masks are constructed
  automatically when the native MM needs them. Matrices built inside `jax.jit`
  from traced arrays, built on the CPU, or used through `vmap` of MV run it
  natively, and redrawn structures of equal shape share one executable.
  Its short-row scratch is bounded by the larger of one int32 entry per
  stored edge, 4 MiB and the output chunk's L2 budget (or one batch when
  larger). The four-lane schedule uses half of L2 on GPUs with at least
  32 MiB L2; other schedules keep the quarter-L2 rule. Large sparse matrices
  retain more batches per launch while bounding short-list growth for tall,
  narrow outputs. The larger allowance applies only when it reduces the
  number of launch groups.
  Matrix construction reads no structure statistics and queries no GPU;
  `check_structure=False` skips every host read of the structure.
- With no backend chosen on a process with a CUDA device, CSR and CSC
  `W @ events` scatter over the mirror with the indexed CUDA kernel (the GPU
  default), as an explicit or global `cuda_raw` already did. Under
  `--xla_gpu_deterministic_ops` and on CPU-only processes the gather is kept.
  A structure built inside `jax.jit` has no mirror and gathers; that warns
  once only when `cuda_raw` was chosen explicitly or globally.
- `CompactBinary` preprocessing follows the usual backend resolution
  (`set_backend`, the per-primitive default and the deterministic-ops flag)
  on the platform it lowers for, instead of picking `cuda_raw` from the
  default device. The CPU default is Numba. `COMPACT_BINARY_PREPROCESS_BACKEND`
  defaults to `None`; set a backend name to force it where available.
- Tuning searches 48 scheduler candidates at 3% and 0.3% density, and
  `init_csr_config()` returns one result per workload. The default scale is
  50. Matrices without an exact workload match use the nearest tuned
  workload by density and mean row length. The store is parsed once per
  file version, saved under a lock with unique temporary files, and a
  corrupt store is backed up with a warning.
- `CSRDelayLayout` and `csr_delay_deliver_layout` keep their API.
  - Delays may be scalar or per edge, in `[0, n_slots)` (was
    `[1, n_slots)`), and `n_slots >= 1` accepts any integer-like value.
  - `build` sorts each row by (delay, column) in one vectorized pass and
    accepts traced weights.
  - The ring keeps its own dtype and unit. float16/bfloat16 rings on Numba
    accumulate in float32.
  - The CUDA kernel adapts threads per work item to segment length (1.3–1.5×
    faster on short rings). Numba is the CPU default.
  - `CSR.delay_layout(delays, n_slots)` returns a `CSRDelayLayout`.
- SDDMM:
  - Every backend tests weighted event activity after casting to the
    cotangent dtype, so an event that rounds to zero never multiplies a
    NaN/Inf cotangent.
  - Native and cuSPARSE paths are differentiable.
  - cuSPARSE uses per-thread, per-device handles and the library that
    matches jaxlib's CUDA major version.
- The Numba exit gate covers CUDA callbacks as well as CPU callbacks.
- Built-in CUDA headers live in `brainevent/include/brainevent/`. They are
  part of the kernel cache key and ship in the wheel.
- Numba CPU kernels skip the Python trampoline after their first call. The
  first successful call of a target compiles a numba `cfunc` for the dtypes
  and ranks it saw, and later calls with those buffers run the kernel from
  it. These calls no longer hold the GIL, so XLA can run independent kernel
  calls at the same time. Other calls, parallel kernels and float16/bfloat16
  buffers still use the Python path. A kernel that raises in the compiled
  entry prints its exception, and the call fails with an XLA error. The
  kernel is not run again (#228).

### Removed

- `HybridConfig` and `get_hybrid_config`. Use `CSRConfig`,
  `load_csr_config` / `save_csr_config` and `init_csr_config`. Accessing
  the old names raises a migration error.
- The non-layout delay delivery: `csr_delay_deliver`, `csr_delay_deliver_p`
  and `CSR.delay_deliver`. Build `CSRDelayLayout.build(...)` (or
  `CSR.delay_layout`) once and call
  `csr_delay_deliver_layout(ring, events, layout, t)` each step. The old
  names raise a migration error.
- TCSR's `backward_algorithm` keyword (`'bptt'` / `'pp_prop'`). Passing it
  raises a `TypeError`. Wrap events in `WeightedArray` for value gradients.
- The internal `brainevent._sddmm` wrappers `sddmm_indices`,
  `sddmm_coo_indices`, `sddmm_bcoo`, `csr_sddmv_dweight_binary` and
  `csr_sddmv_dweight_weighted`. Use `sddmm(A, B, coordinates)`, or
  `csr_sddmv_dweight(..., weighted=False/True)` for vector gradients.

### Fixed

- Numba CPU FFI entries are guarded in native code during interpreter
  shutdown. Once live outputs finish, exit waits for callbacks already
  entering Python and cancels late queued calls before ctypes takes the GIL.
  This prevents a Python 3.13 segmentation fault. Registered callbacks stay
  alive past module cleanup, so an execution queued after its outputs were
  dropped cannot call a freed trampoline (Windows `0xC0000096`).
- A stale or undersized CSR hybrid task queue no longer drops edges.
- SDDMM event gradients with no backend follow a global
  `set_backend('gpu', 'cuda_raw')` as a preference: untransposed products,
  which the CUDA kernel does not support, use JAX instead of raising.
- The CSR and TCSR hybrid kernels compile for GPUs older than sm_80, using a
  shuffle fallback for `__reduce_add_sync`.
- The row-major hybrid MM FFI checks its int32 range. The MM short-row
  scratch is sized per batch group.
- The CUDA delay kernel no longer overflows int32 indexing on very long rings.
- Reloading a kernel after the host compiler was upgraded in place while the
  process runs (for example by the system's package manager) no longer raises
  `KernelRegistrationError` (#278). The compiler versions stay in the cache key, so
  the module is rebuilt, but not in the registration identity.
- A `numba_kernel` compiles its kernel, and the compiled entry, on the thread
  that traces its `ffi_call`, no longer on the XLA thread that runs its first
  call. numba's type inference enters `warnings.catch_warnings`, and its exit
  on that thread could undo a `catch_warnings` or `pytest.warns` block the
  caller had open (#280).

## [0.4.2] - 2026-11-09

A patch release with five fixes. Building a CSR delay layout no longer
compiles a program per shape, and it never aliases the caller's arrays. A
process no longer hangs at exit while a Numba FFI execution is in flight. The
CUDA toolchain finds the headers of a conda CUDA 12 install.

**Requirements:** unchanged from 0.4.1: Python ≥ 3.12, `jax` ≥ 0.9.0
(validated through 0.12.x), `brainunit` ≥ 0.0.8, `numpy` ≥ 2.0.

### Fixed

- `CSRDelayLayout.build` moves its host arrays to the device with
  `jax.device_put` instead of `jnp.asarray`, so a layout of a new size
  compiles nothing (#251). On JAX 0.12, `jnp.asarray` of a NumPy array staged
  one identity program per shape and dtype, about five per new layout. Inside
  a trace the arrays stay constants.
- `CSRDelayLayout.build` copies host arrays before `device_put` (#254), which
  zero-copies a 64-byte-aligned NumPy buffer on jaxlib 0.12.0.1 CPU and ignores
  `may_alias=False`. A caller writing to its array after `build` no longer
  changes the layout.
- The CUDA toolchain finds the headers of a conda environment under
  `<prefix>/targets/<arch>-linux/include` (#261), where conda-forge's
  `cuda-nvcc` and `cuda-cudart-dev` (CUDA 12+) put them. The lookup tried
  `<root>/include` alone, so the header check refused a working `nvcc`
  (E-HDR). Every `nvcc` source (`BRAINEVENT_NVCC_PATH`, `CUDA_HOME` /
  `CUDA_PATH`, `PATH`) now also takes that directory where it exists.
- A process no longer hangs at interpreter exit when an XLA execution that
  calls a Numba FFI target (CPU or CUDA) is still in flight (#256). The target
  is a `ctypes` trampoline into Python; a worker entering it after
  finalization began blocked for good taking the GIL, and the main thread
  deadlocked joining XLA's worker pool. The first Numba FFI handler now
  registers an `atexit` handler that waits for every live JAX array before
  finalization, as JAX does for its own host callbacks. An execution whose
  outputs were all dropped has nothing to wait on and is not covered.
- Exit no longer hangs when every output of an in-flight execution calling a
  Numba CPU FFI target was dropped (#259), which the wait of #256 cannot see.
  The first Numba CPU target now holds one extra reference to the CPU client,
  so finalization never destroys it and never joins a worker parked in the
  trampoline. Trade-off: in such a process the CPU client's destructor does
  not run at exit. Not taken under `jax_debug_leaked_clients_on_clear_backends`.

## [0.4.1] - 2026-11-03

A patch release with one fix. The CPU delay kernel now shares one native
handler across layout shapes, so a network no longer pays one Numba
compilation per delay layout shape on its first run (#215).

**Requirements:** unchanged from 0.4.0: Python ≥ 3.12, `jax` ≥ 0.9.0
(validated through 0.12.x), `brainunit` ≥ 0.0.8, `numpy` ≥ 2.0.

### Fixed

- Content fingerprints of native kernels accept the built-in NumPy scalar
  classes (`np.float32`, `np.float64`, ...) in closures (#215). The CPU
  `csr_delay_deliver` Numba kernel closes over its ring's scalar class, so its
  fingerprint was `None` and every layout shape got its own FFI handler and
  Numba compilation (50 compilations on the first run of a 50-projection
  network). Kernels that differ only in shape now share one handler; `float32`
  and `float64` closures stay distinct, and user-defined classes keep the
  fallback to a per-process name.

## [0.4.0] - 2026-11-02

A minor release with breaking changes from a deep review of the package (#218).
CSR, CSC and FixedNum matrices keep their structure in pytree leaves, so their
index arrays are no longer compiled into every program. JITC matrices default
to the event-driven `corder=True` and draw exactly the requested connection
probability. Many correctness fixes come with it. `dt2t` becomes
differentiable in reverse mode, and JITC connectivity works inside `jax.jit`.
GPU kernels follow `--xla_gpu_deterministic_ops`. Primitives keep their
varying manual axes under `jax.shard_map`. CSR multapses and `CSR.solve` give
correct results on GPU.

**Requirements:** Python ≥ 3.12, `jax` ≥ 0.9.0 (validated through 0.12.x),
`brainunit` ≥ 0.0.8, `numpy` ≥ 2.0.

### ⚠️ Breaking changes & migration

**CSR, CSC, FixedNumPerPre and FixedNumPerPost store their structure as pytree
leaves.** `indices`/`indptr` (and the cached mirror layout and `diag_add` plan)
used to live in pytree metadata. That embedded them as constants in every
compiled program (160 MB of HLO and 10-30x slower compiles at 10M non-zeros),
raised when a second matrix of the same shape was passed to a jitted function,
and broke `lax.scan` carries. They are now ordinary leaves, as in TCSR:

| `0.3.x` | `0.4.0` |
| --- | --- |
| `jax.grad(loss)(W)` | `jax.grad(lambda d: loss(W.with_data(d)))(W.data)`, or `jax.grad(loss, allow_int=True)(W)` |
| `jax.tree.map(f, W)` maps `data` only | `f` also sees the index leaves; use `W.apply(f)` |
| `jax.vmap` with `in_axes=0` / `out_axes=0` for a matrix | pass an axes tree: `jax.tree.map(lambda x: 0 if x is W.data else None, W)` |
| `W.diag_add(d)` under `jax.jit` with `W` an argument | `W = W.prepare_diag_add()` before `jax.jit` |
| `FixedNum*` must be built outside `jax.jit` | build anywhere; value checks run when the indices are concrete |

A matrix whose structure is traced (a jitted-function argument) and that
carries no mirror layout runs the unfavorable direction on a mirror-free path:
a gather for `W @ events` on `cuda_raw` (CSR) and for the FixedNum unfavorable
product, a masked update for CSR `update_on_post` / CSC `update_on_pre`. It
warns once with the new `brainevent.PerformanceWarning`. Call
`W = W.build_weight_indices()` (or pass `precompute_weight_indices=True`)
before `jax.jit` to keep it event-driven. A matrix closed over by the jitted
function has a concrete structure and builds and caches the mirror as before.

**`buffers` on CSR/CSC/FixedNum is a read-only view of the structure caches.**
Only the mirror (`'csc'` for CSR and FixedNum, `'csr'` for CSC) and
`'diag_positions'` are accepted; other names raise `ValueError`.

**The hybrid task workspace is gone.** `binary_csrmv`, `binary_csrmm`,
`binary_csrmv_indexed` and `binary_csrmm_indexed` no longer need
`workspace=`; a passed workspace is ignored with a `DeprecationWarning`. The
`cuda_raw` kernels size their task queue from static shapes plus an optional
`max_row_nnz=` hint, and the `*_p_call` functions return only the result.

**JITC matrices (`JITCScalar*`, `JITCNormal*`, `JITCUniform*`) default to
`corder=True`.** `corder` picks which index owns a random stream. With
`True` (one stream per row) `events @ M`, the usual spikes-times-weights
product, walks only the active rows, and `M @ x` is a row-parallel gather.
The other two directions trade places (µs per step, n = 100k, p = 0.01, 1%
active events, RTX 3090, scalar weights):

| product | `corder=False` (0.3.x default) | `corder=True` (0.4.0 default) |
| --- | --- | --- |
| `events @ M` | 438 | 55 |
| `M @ x` | 1768 | 434 |
| `M @ events` | 56 | 441 |
| dense `x @ M` | 428 | 1775 |

A matrix built without `corder=` draws a different connectivity than in
0.3.x. Pass `corder=False` (or `event_side='right'`) to reproduce 0.3.x
matrices and speeds, for example for rate models that compute dense `x @ M`. `M.T` flips the flag,
so a matrix and its transpose always name the same connectivity.

**JITC connection probabilities are exact.** The walk used to visit a
fraction `2 / ceil(2 / p)` of the entries: 0.5 for `p = 0.6` and 0.667 for
`p = 0.9`. It now walks with stride `floor(2 / p)` and drops candidates with
a stateless per-entry hash, so the density is `p` (to `2**-24`) on every
backend, bit for bit. When `2 / p` is an integer (`p` = 1, 0.5, 0.25, 0.2,
0.1, 0.05, 0.02, 0.01, 1/3, ...) nothing is dropped and the matrix is
bit-identical to 0.3.x for the same `corder`; for other `p` the matrix
changes. The hash costs nothing on scatter products. On gather products it
costs up to ~30% for scalar weights and ~10% for normal weights, and only
when `2 / p` is not an integer. The low-level `clen` operand of the JITC
`*_p_call` functions is now the int32 pair `(cl, thr)` of shape `(2,)`.

### Added

- `brainevent.PerformanceWarning`, raised once per fallback when an operation
  runs correctly on a slower path.
- `CSR/CSC.prepare_diag_add()`; `precompute_weight_indices=` on the CSR/CSC
  constructors; `max_row_nnz=` on the public binary CSR functions.
- `event_side='left' | 'right'` on the JITC classes: a readable alias of `corder`
  that names the event-driven product (`events @ M` or `M @ events`), plus a
  read-only `M.event_side`. An event product on the other side emits a one-time
  `PerformanceWarning` that names the setting to use.
- Reverse-mode AD (`jax.grad`, `jax.vjp`) for `dt2t` / `dt2t_transposed` on
  CSR, CSC and TCSR (and `csrmv_dt2t`, `csrmm_dt2t`, `cscmv_dt2t`,
  `cscmm_dt2t`), with respect to both `y` and the weights. JITC `dt2t` is now
  differentiable with respect to the weight parameters (`weight`,
  `w_loc`/`w_scale`, `w_low`/`w_high`); forward values are unchanged.
- `M.prepare_structure()` and `M.structure` on the JITC classes: the connectivity
  as pytree leaves, so a JITC matrix passed into `jax.jit` as an argument (traced
  `prob` / `seed`) supports `tocsr`, `dt2t` and `dt2t_transposed`, and the
  connectivity is a program input instead of an embedded constant. Weight-only
  operations keep it; `.T` and new `prob` / `seed` values drop it.

### Changed

- Functional products (`csrmv`/`csrmm`, `fcnmv`/`fcnmm`, `jits*`/`jitn*`/`jitu*`
  `mv`/`mm`) promote the weight and the vector/matrix operand to a common float
  dtype (`jnp.result_type`); non-float results raise `TypeError`. Mixed dtypes
  used to read garbage on CUDA (`csrmm` with an int32 `B`: error 10.5) or crash
  numba (bf16 vectors).
- `dt2t`/`dt2t_transposed` on CSR, CSC and TCSR (and `csrmv_dt2t`,
  `csrmm_dt2t`, `cscmv_dt2t`, `cscmm_dt2t`), `CSR/CSC.diag_add` and
  `CSR/CSC.solve` promote their operands the same way. With `jax_enable_x64`
  on, a float32 matrix combined with a default-dtype (float64) array such as
  `jnp.ones(n)` used to raise an `AssertionError` or `ValueError`.
- `JITCUniform*` accepts `w_low > w_high` (same distribution as the ordered
  bounds), so `-M`, `M * c` with `c < 0` and `c - M` work.
- JITC normal/uniform operators whose result leaves the family (`c / M`;
  `abs(M)` for normal, and for uniform when the bounds straddle zero) raise
  `UnsupportedOperationError` instead of returning a wrong matrix.
- The functional JITC products (`jits`, `jitsmv`, ..., `binary_jitumm`) raise
  `ValueError` for a concrete `prob` that is not a finite scalar in `[0, 1]`
  (NaN and values above 1 gave a fully connected matrix, negative values an
  empty one). A traced `prob` cannot be checked and is clipped.
- `brainevent.config.set_backend` raises `ValueError` for platforms other than
  `'cpu'`, `'gpu'` and `'tpu'`; `set_backend('cuda', ...)` used to be a silent
  no-op.

### Fixed

- **Every primitive keeps the varying manual axes (`vma`) under `jax.shard_map`
  (#245).** With `check_vma=True` (the default), outputs were typed as
  replicated over the mesh axes, even when the inputs varied over them. A
  `fori_loop` or `scan` whose carry was a brainevent output then raised a
  `TypeError`. Reverse mode summed each shard's cotangent over all shards, so a
  per-shard weight gradient also contained the other shards' gradients; with
  replicated weights, `jax.grad` raised `ValueError`. Each output now varies
  over the union of the inputs' axes. An operand that varies over fewer axes is
  first marked varying (`jax.lax.pcast`), as jax primitives do, so the
  cotangent of a replicated operand is summed over the shards. This cast is
  made even when `jax_auto_pcast` is `False`, which makes jax's own operations
  reject such operands instead; it is the cast jax inserts by default, and the
  gradients are correct. The dt2t `y` cotangent, the `cusparse` binary products,
  the `cublas` dense binary products and the TCSR `cuda_raw` weight cotangents
  keep the axes too (jax's `jax.experimental.sparse` ops and `jax.ffi.ffi_call`
  type their results as replicated). The CSR mat-mat weight cotangent (SDDMM)
  is computed in jnp when an operand varies, so second-order reverse mode stays
  per shard; otherwise jax's `bcoo_dot_general_sampled` still computes it.
  Outside `shard_map` and under `check_vma=False`, nothing changes.
- **`CSR.solve` / `CSC.solve` / `csr_solve` add repeated entries and accept
  unsorted columns (#225).** jax's `spsolve` assumes a canonical CSR. With a
  repeated `(row, col)` entry, the GPU (cuSOLVER) solve kept one copy and
  returned a wrong solution without an error. The CPU (SciPy) solve raised
  `ValueError: WRITEBACKIFCOPY base is read-only`, and also did so for unsorted
  columns. The matrix is now made canonical inside the graph before the solve;
  an already canonical matrix gives the same bits as before. Gradients in
  forward and reverse mode go through `jax.lax.custom_linear_solve`, and a
  `data` of shape `(1,)` is a weight shared by every entry.
- **A CSR with more stored entries than matrix elements works on GPU (#223).**
  Repeated `(row, col)` entries (e.g. multapses) add. When they outnumber the
  elements (`nse > rows * cols`), a float product with heterogeneous weights on
  the default `cuda_raw` backend crashed in cuSPARSE (`cusparseCreateCsr`:
  invalid value). So did the opt-in `cusparse` backend of the binary CSR and
  TCSR products. Those kernels now take the exact pure-JAX kernel of the
  primitive in this case. Matrices with `nse <= rows * cols` still use cuSPARSE.
- JITC `tocsr()`, `jit*_to_csr` and `dt2t` / `dt2t_transposed` work under
  `jax.jit`, `jax.vmap` and `jax.grad` (they failed in any trace: the count pass
  was traced and then read back). The connectivity is drawn at trace time, so a
  matrix must be closed over or prepared with `prepare_structure()`; otherwise a
  `ValueError` says so. `tocsr().data` is differentiable with respect to the
  weight parameters. `corder=False` now fills with the deterministic row-stream
  kernel over the transposed shape (same matrix, bit for bit) instead of the
  atomic column-stream fill.
- **`--xla_gpu_deterministic_ops` reaches brainevent's GPU kernels (#216).** The
  default `cuda_raw` kernels add with float atomics, so their results varied
  from call to call even when XLA was asked for deterministic ops. With the flag
  set in `XLA_FLAGS`, primitives without an explicit backend choice now lower
  with `jax_raw` on GPU, which follows the flag; a primitive without a `jax_raw`
  GPU kernel warns once. Explicit `backend=` / `set_backend` choices are kept.
- A CSR/CSC/FixedNum matrix closed over by two jitted functions raised
  `UnexpectedTracerError` after its first binary product (the lazily built
  task workspace was a tracer cached on the matrix), also after
  `jax.clear_caches()` or `brainevent.config.set_backend`.
- `events @ csr.T` on `cuda_raw` after `events @ csr` gave wrong results (up
  to 4.0 absolute error on heavy-row matrices): the cached task workspace was
  sized for the other orientation.
- `jax.eval_shape`, `jax.jit(f).lower(W, x)` and `jax.tree.map` with
  non-array leaves crashed on CSR/CSC (the pytree unflatten ran the
  constructor's validation).
- `CSR * CSR` with shared structure raised `TypeError`; `CSR/CSC ± scalar`
  raised `AttributeError`.
- The CSR/CSC constructors accepted `data` of a size other than 1 or `nse`,
  which gave wrong products.
- `CSC.solve` solved `W^T x = b`; `CSR.solve` ignored `tol` and `reorder`.
- `events @ FixedNum*` returned the transpose on `cuda_raw` when the batch
  size equaled `n_post` (the output layout was guessed from shapes; gradients
  were affected too). FixedNum `*` and `/` with a same-shape dense array always
  failed.
- `JITCNormal*` `*`, `/` and `-M` changed only `wloc`; `JITCUniform*` `-M` and
  `c - M` raised. `.sum()` returned the bare weight (scalar) or raised
  (normal, uniform); it is now exact, with units.
- JITC weight gradients passed Python literals to the kernels: under x64 the
  CUDA kernel read float32 buffers as float64 (`grad(jitnmv)` 3.29 instead of
  407) and `jitumv`/`jitu` gradients raised. Gradients now keep the weight
  dtype.
- `CompactBinary` was exported and documented as an event type, but no matrix
  product accepted it.
- TCSR: the `cuda_raw` binary weight gradient now falls back for batch sizes
  outside 4..512; matrices with no non-zeros work on GPU; `vmap` over events on
  a non-leading axis and over weights works.
- `csr_delay_deliver` and `csr_delay_deliver_layout` crashed on the numba
  backend with float16/bfloat16 events.
- `csr_slice_rows` on CUDA overwrote duplicate columns instead of summing them.
- `csrmm` transpose rules failed on symbolic-zero cotangents.
- `brainevent benchmark-performance` recorded every JITC and dense binary
  configuration as failed (bad benchmark data), and on GPU the FixedNum
  `transpose=False` matvec and, without x64, the TCSR float configurations.
- `import brainevent` failed when `$HOME` was not writable. The compile cache
  is now created on first use and falls back to a temporary directory with a
  warning; an explicitly configured directory that cannot be created raises.
- LFSR seeds whose components wrapped below their minimum (for example -1, -2
  or 2**32 - 1) produced an all-zero random stream; negative seeds raised
  `OverflowError` in the pallas generators. Other seeds are unchanged.
- `brainevent.config.set_numba_parallel` had no effect on kernels that were
  already compiled: the FFI target ignored numba's compile options, and JAX
  kept the cached executables. It now clears JAX caches when the value changes.
  Enabling it speeds up the CPU gather kernels 3-5x (`CSR @ b`, 20k x 200).
- The JITC `corder` docstrings described a memory layout and claimed that
  `corder=False` makes `transpose=True` use the transpose of the
  `transpose=False` matrix. The rule is `transpose=True, corder=not c` uses
  the transpose of the matrix drawn by `transpose=False, corder=c`.
- Docstrings and error messages referred to a non-existent
  `brainevent.set_backend`; they now use `brainevent.config.set_backend`.

### Performance

- A CSR/CSC/FixedNum matrix passed to a jitted function no longer embeds its
  index arrays in the compiled program. First call (trace, compile, run) of
  `jax.jit(lambda M, s: BinaryArray(s) @ M)` on an RTX 3090: 0.26 s -> 0.04 s
  at 10M non-zeros, 2.2 s -> 0.02 s at 100M. Per-step event-product times are
  unchanged (within 1 µs, `lax.scan`, 4k-100k neurons).
- `events @ M` on a default-constructed JITC matrix is event-driven:
  438 µs -> 55 µs per step (n = 100k, p = 0.01, RTX 3090; see the `corder`
  table above for the other directions).
- `CSRDelayLayout.build` (and `CSR.delay_layout`) sorts one chunk of whole rows
  at a time, with 16-bit radix keys, and writes its outputs in their final
  dtypes (#229). Its NumPy temporaries fall from 36-40 to 13 B/edge. The build
  takes 2.0 s -> 0.29 s at 2e7 edges and 11.8 s -> 1.5 s at 1e8 (CPU); it gains
  less (4.1 s -> 2.4 s) when `delay_ptr` dominates, with 2e6 rows of 10 edges.
  The layout is bit-identical. A malformed `indptr` (not starting at 0, or
  decreasing) now raises a `ValueError` that says so.

### Known limitations

- On CPU the default numba kernels raise for float16/bfloat16 weights (CSR/CSC,
  TCSR, JITC, and the FixedNum event products). Compute in float32 on CPU;
  the GPU backends accept half precision.
- JITC `prob` and `seed` are pytree leaves, so they are traced inside
  `jax.jit` and visible to `jax.tree.map`; they are not differentiable.
- `CSR.tocoo().todense()` drops duplicate entries on GPU. The COO type and
  its `todense` come from `brainunit`, whose GPU path (cuSPARSE via JAX) does
  not sum duplicates; `CSR.todense()` is correct.

### Internal

- `.github/workflows/jax-ffi-compat.yml` checks PyPI daily for a jax release
  newer than `_MAX_VALIDATED_JAX`. It runs the numba FFI bridge tests and every
  numba/native kernel variant on Linux, macOS and Windows. Then it opens a PR
  that bumps the validated version, or opens a jax-compat issue that lists the
  failures (#213).
- A conftest guard fails any test that leaks the `jax_enable_x64` state; tests
  that need 64-bit dtypes opt in with `with_jax_x64` (#219). The test of an
  unwritable cache directory simulates it portably, so it also runs on Windows
  CI (#222).
- Completed release checklists and finished chore specs were removed, and `AGENTS.md` asks for a spec only when it guides the
  implementation (#213, #214). The package author email is
  `chaobrain@outlook.com`.

## [0.3.0] - 2026-10-24

A minor release driven by brainpy.state's upstream issues. It makes "active
event" mean the same thing on every backend, closes a family of CUDA event-ABI
bugs, and adds three features spiking simulators asked for: value-weighted
events, differentiable plasticity with user-defined per-edge rules, and fused
per-edge-delay spike delivery.

**Requirements:** Python ≥ 3.12, `jax` ≥ 0.9.0 (validated through 0.12.x),
`brainunit` ≥ 0.0.8, `numpy` ≥ 2.0.

### ⚠️ Breaking changes & migration

**A numeric event is active iff `x != 0`, on every backend.** Most kernels used
to test `x > 0`, some tested `x != 0`, and the dense `jax_raw` kernels did not
threshold at all. Every backend (numba, jax_raw, cuda_raw, cusparse,
cublas) and every operation (matmul, plasticity, compaction, bit-packing) now
uses `x != 0` (boolean events: `x`). **Negative and NaN events are now
active.** Code that relied on `x > 0` thresholding should pass `x > 0`
explicitly:

| `0.2.x` | `0.3.0` |
| --- | --- |
| `BinaryArray(v - v_th) @ W` (negative = silent) | `BinaryArray(v > v_th) @ W` |

**Binary weight gradients use the event mask (#198).** The weight cotangent of
binary CSR/CSC (+ indexed), dense, FixedNum and JITC scalar/normal products was
built from the raw event values instead of the `{0, 1}` mask the forward pass
uses. Gradients recorded with non-boolean events change; boolean events are
unaffected. Event gradients keep the straight-through estimator `W^T ct`.

**`BitPackedBinary @ CSR/CSC/FixedNum*/JITC*/TCSR`** now takes the binary
event path; it used to fall through to a float product on the raw values.

### Added

- **`brainevent.WeightedArray`** (#201): value-weighted events. `WeightedArray(x) @ M`
  computes the exact `x @ dense(M)` while visiting only entries with `x != 0`;
  signed int8/uint8/int16/int32 and float16/bfloat16/float32/float64 values;
  exact JVP/VJP (integer events get `float0` cotangents). Event-driven for
  dense, CSR/CSC (+ indexed), FixedNumPerPre/Post, TCSR and JITC
  scalar/normal/uniform, on numba, jax_raw and cuda_raw. Binary primitives
  gain a static `weighted=False` keyword. `BinaryArray` is unchanged and is not
  related to `WeightedArray` by inheritance.
- **Differentiable plasticity** (#202): JVP and transpose rules for
  `binary_csr_plast`, `csr2csc_on_post`, `fcn_plasticity_row` and the dense
  plasticity primitives, w.r.t. both the weight and the trace, so
  `update_csr_on_binary_pre/post`, the CSC, FixedNum and dense variants work
  under `jax.grad`, `jax.jvp` and `jax.vmap`.
- **Generic per-edge plasticity rules** (#202): `csr_apply_on_pre` /
  `csr_apply_on_post` and `CSR.apply_on_pre` / `CSR.apply_on_post` apply a
  user rule `rule(edge_state, pre, post, params)` to the edges of spiking
  rows/columns, with a pytree edge state (e.g. weight + eligibility trace) and
  gradients through the rule parameters. Pure JAX: the rule is evaluated on
  every edge (O(nse)) and masked to the spiking ones.
- **`csr_delay_deliver` / `CSR.delay_deliver`** (#203): fused per-edge-delay
  spike delivery `ring[(t + d_e) % L, post(e)] += w_e * f(x)[pre(e)]` into an
  arrival ring buffer; binary or weighted payloads (inferred from a
  `WeightedArray`), homogeneous/heterogeneous weights, jax_raw/numba/cuda_raw,
  autodiff, `vmap`, units. The numba kernel indexes with unsigned integers
  and computes slots without branches: 0.48–1.23x the scalar-delay
  `BinaryArray @ CSR` step on one CPU core at 1–5 % firing.
- **`CSRDelayLayout` / `csr_delay_deliver_layout` / `CSR.delay_layout`**
  (#203, #205): a precomputed layout that sorts each row's edges by delay.
  The GPU kernel delivers all active rows delay by delay, so concurrent
  writes share one ring row in L2: 1.03–1.28x the scalar-delay step on an
  RTX 3090 at 1–5 % firing (the row-major `csr_delay_deliver` kernel is
  1.4–2.9x, limited by random writes into a ring larger than L2). Weights
  live in layout order (`with_data` / `original_data` convert).
- `brainevent._test_util.check_event_op_grads`, a reusable gradient checker for
  event operators (forward, VJP, JVP/VJP identity, `vmap`).

### Fixed

- **CUDA event ABI (#199, #204).** float64, float16, bfloat16 and integer events
  were fed into float32 kernels in ~14 cuda_raw paths (CSR indexed, dense mv/mm,
  FCN mm, TCSR, CSR/dense/FCN plasticity): silent garbage or out-of-bounds reads.
  Every binary cuda_raw lowering now normalizes events through one ABI table.
- **No more `abort()`** in CUDA host code (#199): dtype, dispatch, index,
  grid-size and cuBLAS checks raise a Python exception instead of killing the
  process.
- NaN events are active on numba (the event kernels no longer use the
  `nnan`/`ninf` fast-math flags); f16/bf16 events work on numba.
- `jit_normal` weight JVP; FixedNum cuda_raw batching over the event axis.
- `fcnmm` scatter path: the `(n_pre, n_conn, n)` temporary is chunked over
  output columns, so `vmap`ped products no longer exhaust GPU memory
  (5.7 GiB → 0.02 GiB for the batching test).
- `csr_to_csc_index` emits no `FutureWarning` under x64 (#200; regression test).
- **Inactive events contribute exactly zero on every backend.** A NaN/±Inf
  weight (or JITC weight parameter, or plasticity trace) on an inactive event
  used to reach the output on the `jax_raw`, gather-style CUDA, cuSPARSE and
  cuBLAS paths (`0 * NaN = NaN`) but not on the event-driven kernels. Every
  backend now selects on activity; weight cotangents of inactive events are
  exactly zero. Library backends keep their fast path when all weights are
  finite and fall back to a select-based kernel otherwise. Active events with
  non-finite weights still propagate NaN/Inf.
- Intermittent `KernelRegistrationError: ... already registered to different
  content` in multi-worker GPU test runs: a toolchain test leaked the nvcc
  discovery preference, so later kernels in the same process were built with
  a different nvcc. Fixed, and a suite-wide fixture now fails any test that
  leaks the toolchain state.

### Changed

- The numba FFI bridge is validated through jax 0.12 (no more "untested jax"
  warning on 0.12.x).
- TCSR: native float SpMV/SpMM, complete data API (`sum`, `apply`, arithmetic,
  indexing, `slice_rows`), `dt2t` primitives; `TCSR` exported at top level (#195).
- `apply` must preserve the value shape; logical `sum` added to CSR/CSC/FCN/TCSR.
- Indexed CSR CUDA kernels read `perm` through the `indptr` dtype and reject
  mismatches.
- Python ≥ 3.12 and `jax` ≥ 0.9.0 are required (also stated in
  `AGENTS.md` and `CONTRIBUTING.md`).
- TCSR tests sit next to their modules (no more `_tcsr/test/`).

### Performance

- Binary-path timings are unchanged within noise. Weighted/binary time ratio
  0.85–1.12 across formats. First-call CUDA compile of the CSR modules grows
  from 39 s to 51 s (extra weighted instantiations).

## [0.2.1] - 2026-08-09

A follow-up to `0.2.0` that removes the mv/mm split from the just-in-time
connectivity (JITC) families, restores the daily JAX compatibility matrix to
green, and brings the API reference back in sync with the public surface.

*JITC.* `0.2.0` exposed the fact that the mv and mm light kernels drew
*different* connectivity for the same `(prob, seed, shape)` by making the
difference explicit: a required `matrix_mode` keyword and `mat.mv` / `mat.mm`
materialization views. `0.2.1` removes the difference instead. Every JITC entry
point — scalar, normal and uniform, float and binary, dense, CSR and `dt2t` —
now draws the 32-lane mv matrix on every backend, so `matrix_mode` and the two
views are gone and `todense()` / `tocsr()` / `tocsc()` / `tocoo()` are
unambiguous again. Signatures return to their `0.1.2` shape (#190).

*Compatibility.* The Daily CI matrix now pins `0.10.0` alongside `0.8.0` and
`0.9.0`, and the operator test that broke on pinned JAX ≤ 0.9 has been made
independent of JAX's traceback-filtering behaviour.

**Requirements:** unchanged from `0.2.0` — Python ≥ 3.11, `jax` ≥ 0.8.0
(validated through 0.11.x), `brainunit` ≥ 0.0.8, `numpy` ≥ 2.0.

### ⚠️ Breaking changes & migration

`0.2.0` shipped the mv/mm split to PyPI, so the removal below is a breaking
change for code written against that release. Code written against `0.1.2` or
earlier needs no changes.

| `0.2.0` usage | `0.2.1` usage |
| --- | --- |
| `jits(w, prob, seed, shape=..., matrix_mode='mv')`, and likewise `jitn` / `jitu` | drop the keyword: `jits(w, prob, seed, shape=...)` |
| `jitsmm(..., matrix_mode='mm')`, `jitnmm`, `jitumm`, `binary_jitsmm`, `binary_jitnmm`, `binary_jitumm` | drop the keyword |
| `mat.mv.todense()` / `mat.mm.todense()` (and `.tocsr()`, `.tocsc()`, `.tocoo()`) | `mat.todense()` / `mat.tocsr()` / `mat.tocsc()` / `mat.tocoo()` |
| `from brainevent._typing import MatrixMode` | removed; there is no mode to annotate |

**Matrix-matrix JITC results recorded with `0.2.0` change.** The mm kernels
drew a 4-lane residue-class matrix; they now draw the 32-lane mv matrix, so
`jitsmm` / `jitnmm` / `jitumm` and their `binary_*` counterparts return
different — not merely reordered — values for the same `(weight, prob, seed,
shape, corder)`. Matrix-vector results are bit-identical to `0.2.0`. Re-record
any golden outputs captured from an mm path; as in `0.2.0`, seeds are not
portable across the change.

The upside is the invariant that motivated the work: for a given `(weight,
prob, seed, shape, corder)`, `jits`, `jitsmv`, `jitsmm`, `binary_jitsmv`,
`binary_jitsmm`, `jits_to_csr` and `jitsmv_dt2t` — and the `jitn` / `jitu`
equivalents — now materialize one matrix, identically on `numba` and
`cuda_raw`. A model that moves between the matrix-vector and matrix-matrix
paths, or between CPU and GPU, keeps its connectivity.

### Changed

- **JITC connectivity is mode-free.** `matrix_mode` is removed from every public
  and internal JITC entry point, and the mm generation path is folded onto the
  mv walk (`_LANE_STRIDE` = 32) in both the `numba` kernels and the CUDA
  sources (#190).
- **`todense()` / `tocsr()` / `tocsc()` / `tocoo()` work directly** on
  `JITCScalarR`/`C`, `JITCNormalR`/`C` and `JITCUniformR`/`C` again. In `0.2.0`
  they raised `NotImplementedError` and directed callers to `mat.mv` / `mat.mm`.
- **Daily CI covers every supported JAX minor.** The `jax-version` matrix is
  `[ "0.8.0", "0.9.0", "0.10.0", "" ]`; the empty entry continues to track the
  newest release.

### Fixed

- **Daily CI Tests failed on the pinned-JAX legs.**
  `test_f17_kernel_generator_failure_is_wrapped_with_alternatives` asserted that
  the kernel-generator exception was the *direct* `__cause__` of the raised
  `KernelCompilationError`. `jax._src.traceback_util.api_boundary` splices a
  synthetic frame (`UnfilteredStackTrace` on JAX 0.10,
  `JaxStackTraceBeforeTransformation` on 0.8/0.9) into the cause chain,
  demoting the real cause by one level; whether it does so depends on the
  default `jax_traceback_filtering` mode, which differs across JAX minors. The
  assertion now walks the whole chain, so it holds regardless of how many frames
  JAX inserts. Library behaviour was correct throughout — only the test was
  over-specific.

### Removed

- `matrix_mode` keyword, the `mat.mv` / `mat.mm` materialization views, the
  `MatrixMode` type alias, and the `NotImplementedError` guards that the split
  required (#190).
- The mm-specific CUDA generation kernels and their `numba` counterparts: the
  JITC `.cu` sources shed 3,439 lines against 468 added, since one drawn matrix
  needs one walk.

### Documentation

- **API reference re-synchronized with `brainevent.__all__`.** 41 stale
  `autosummary` entries were removed — symbols retired in `0.2.0`
  (`csr_solve`, `IndexedBinary1d` / `IndexedBinary2d`,
  `IndexedEventRepresentation`, `indexed_binary_dense*`, `binary_array_index`,
  `BenchmarkReport`, `register_cuda_kernels`) and 30 `lfsr*` / `get_numba_*`
  helpers that live in a private module and never resolved. 44 public exports
  gained a reference page, among them `BitPackedBinary`, `CompactBinary`,
  `bitpack`, `Dense`, `binary_csrm{v,m}_indexed`, the CSC and fixed-connectivity
  plasticity operators, the `CompilerBackend` hierarchy, the primitive-registry
  accessors and the hybrid-CSR scheduling knobs.
- **Exception hierarchy documented in one place.** `BrainEventError` and its
  nineteen subclasses now appear in `errors.rst`, grouped by subtree and
  preceded by the inheritance tree; `operator.rst` cross-references it instead
  of documenting four of them separately.
- **Two broken snippets fixed.** The quickstart and the E/I-network how-to
  constructed `JITCScalarR` and `FixedPostNumConn` from `num_pre=` / `num_post=`
  / `conn_num=` / `weight=` / `seed=` keywords that these constructors have not
  accepted since at least `0.1.2`, so both raised `TypeError` as written; the
  quickstart also built a `CSR` from undefined names. Both are rewritten against
  the real constructors and were executed end to end.
- **Deprecated aliases replaced throughout the prose docs and tutorials.**
  `FixedPreNumConn` → `FixedNumPerPost` and `FixedPostNumConn` →
  `FixedNumPerPre` (the mapping is crossed) across the explanation pages,
  how-to guides and the two data-structure notebooks; the removed
  `IndexedBinary1d` / `IndexedBinary2d` give way to `BitPackedBinary` /
  `CompactBinary`.

### Internal

- `brainevent/__init___test.py` guards the reference against future drift: every
  `autosummary` entry must resolve on its `currentmodule`, every name in
  `brainevent.__all__` and `brainevent.config.__all__` must be documented exactly
  once, and deprecated aliases must stay undocumented.
- The full suite was re-run against pinned `jax` 0.8.0, 0.9.0 and 0.10.x before
  release.

## [0.2.0] - 2026-08-08

A correctness release spanning three layers of the stack.

*Data structures.* The just-in-time-connectivity (JITC) families now draw **the
same matrix on CPU and GPU**: the `numba` kernels were rebuilt on the CUDA
light-RNG walk, replacing the LFSR generators that silently produced different
connectivity per platform. The compressed-sparse representations validate their
structure at construction and support `int64` `indptr` for matrices whose `nnz`
exceeds the `int32` range, and a first-class `Dense` representation joins the
data-representation family (#179).

*Operator machinery.* A hardening pass over `brainevent._op` fixes the 19
defects catalogued in the 2026-07-16 operator-registration audit: stale backend dispatch after runtime
backend switches, silently dropped JVP rules, incomplete compilation-cache keys,
order-dependent FFI target names, and incorrect `vmap` execution of `numba.cuda`
kernels, among others (#187).

*CUDA kernels.* A scan of the whole `.cu` tree fixes an out-of-bounds
shared-memory request that aborted the CUDA context for `float64`
`binary_csrmm`, widens 54 index expressions that wrapped past `INT32_MAX`,
restores the missing warp-per-row CSRMV dispatch tier (up to 3.4× on the row
lengths typical of sparse connectivity), and retires 154 unreachable kernel
entry points (#185, #188).

The retired `pararnn` subpackage is removed (#177).

**Requirements:** Python ≥ 3.11, `jax` ≥ 0.8.0 (validated through 0.11.x),
`brainunit` ≥ 0.0.8, `numpy` ≥ 2.0. (The `jax` ≥ 0.8 and `numpy` ≥ 2.0 floors
were raised during `0.1.2` by #171; the `0.1.2` notes below understate them.)

### ⚠️ Breaking changes & migration

| Old usage | New usage |
| --- | --- |
| `mat.todense()` / `.tocsr()` / `.tocsc()` / `.tocoo()` on any `JITCScalarR`/`C`, `JITCNormalR`/`C`, `JITCUniformR`/`C` | `mat.mv.todense()` (the matrix behind `mat @ vector`) or `mat.mm.todense()` (the matrix behind `mat @ matrix`); the bare calls now raise `NotImplementedError` |
| `jits(w, prob, seed, shape=...)` / `jitn(...)` / `jitu(...)` | `matrix_mode='mv'` or `matrix_mode='mm'` is now a **required** keyword |
| `numba`-backend JITC results computed with `0.1.x` | values change: the CPU kernels now draw the CUDA matrix. Re-record any CPU golden outputs; seeds are not portable across `0.1.x` → `0.2.0` |
| `CSR(...)` / `CSC(...)` with malformed `indices` / `indptr` | now raises `TypeError` / `ValueError` / `OverflowError` at construction instead of failing later inside a kernel |
| `CSR.fromdense(..., index_dtype=jnp.int64)` | raises — `indices` are always `int32`; use `indptr_dtype=` to control offset precision |
| `load_cuda_inline(..., replace=True)` / `force_rebuild=True` with *changed* source in a live process | raises `KernelRegistrationError`; register under a new `name=` to iterate on a kernel within one process (see _Changed_) |
| Explicit CUDA entry points `binary_csrm{v,m}_{nt_thread,nt_warp,nt_block,t_warp}_*`, `csr_slice_rows_{thread,warp,block}_*`, `binary_fcnmm_araw_*`, `binary_fcnmv_scatter_*_float_*`, `dt2t_{row_thread,row_warp,nz_thread}_*` | the auto-dispatching wrappers (`*_nt_auto*`, `*_hybrid`), which select the same device kernels internally |
| `import brainevent.pararnn` | removed, with no replacement |

Three of these deserve a note.

**JITC CPU/GPU parity changes CPU numbers.** In `0.1.x` the `numba` kernels
generated connectivity with an LFSR stream while the `cuda_raw` kernels used the
light-RNG chunk/lane walk, so the *same* `(prob, seed, shape)` described a
different matrix on each platform. The `numba` kernels now reproduce the CUDA
walk exactly, so a model moved between CPU and GPU keeps its connectivity — but
CPU results recorded against `0.1.x` will not reproduce. Only the drawn matrix
changed; the operator semantics did not.

**`mv` and `mm` are genuinely different matrices.** The light kernels walk 32
lanes for matrix-vector and 4 threads (AW-T4) for matrix-matrix, and the stride
is part of the drawn matrix. Bare materialization was therefore ambiguous and
silently returned the mv matrix even when the caller was about to use `mm`; it
now raises, and the `mat.mv` / `mat.mm` views select explicitly.

**The removed CUDA entry points were already unreachable from Python.** A
reachability pass over every `// @BE` annotation against every kernel-name
template in the package found that no Python path could name them; the
`__global__` kernels behind the auto-dispatched families are retained and still
launched internally.

### Added

- **`Dense` — an explicit dense data representation (`brainevent.Dense`).** The
  dense counterpart to `CSR` / `CSC` / `FixedNumPerPre` / `FixedNumPerPost`,
  holding the full weight matrix as its single pytree leaf while exposing the
  same representation contract: unit-aware `data`, `shape`, `backend`, named
  `buffers`, event-driven binary matmul dispatch (`@` with `BinaryArray` /
  `BitPackedBinary`), and the `update_dense_on_binary_pre` / `_post` plasticity
  helpers. It is a registered pytree, so it passes through `jax.jit` in the same
  style as the sparse families.
- **`int64` `indptr` support for `CSR` / `CSC`.** The constructors and
  `CSR.fromdense` take `indptr_dtype`: `"auto"` (default) keeps `int32` and
  promotes to `int64` only when `nnz` exceeds the `int32` range; an explicit
  `int32` raises `OverflowError` rather than truncating. `int64` offsets require
  `jax_enable_x64` — the library refuses with an actionable error instead of
  toggling the global config on your behalf, since JAX would otherwise silently
  downcast. `indices` stay `int32` in every case: they are secondary-axis
  coordinates bounded by the matrix dimension, so widening them would cost
  bandwidth for nothing.
- **Tunable CSR hybrid CUDA scheduler (`HybridConfig`, `get_hybrid_config`,
  `init_csr_config`).** The four hybrid kernels (`binary_csrmv_hybrid.cu`,
  `binary_csrmm_hybrid.cu`, and their `binary_indexed_*` siblings) expose
  `block_size`, `fixed_scatter_blocks`, `tpr_threshold`, and `task_nnz` as
  `-DBE_HYBRID_*` compile-time constants. `init_csr_config()` benchmarks
  candidate configurations by compiling the *production* kernel and persists the
  winner per GPU model to `<cache_dir>/csr_hybrid_config.json`; later processes
  pick it up through `get_hybrid_config()`. Resolution order is
  `$BRAINEVENT_CSR_HYBRID_CONFIG` (a JSON object, for CI and one-off overrides)
  → the per-`device_kind` entry in the cache file → the defaults baked into the
  `.cu` sources. The same function sizes the host-side task workspace, so the
  compiled `.so` and the Python allocation can no longer drift apart.
  `init_csr_config` is GPU-only, never runs automatically, and must not be
  called inside a JIT closure.
- **`'cublas'` GPU backend for `binary_densemv` / `binary_densemm`.** A cuBLAS
  dense path (`float32` weights, `bool` spikes) alongside the event-driven
  `cuda_raw` default and the `jax_raw` reference; useful as a dense-throughput
  baseline at high spike rates. `libcublas` is located in the installed `nvidia`
  CUDA Python packages at load time.
- **`mat.mv` / `mat.mm` materialization views on every JITC family.** Each view
  exposes `todense` / `tocsr` / `tocsc` / `tocoo` for the matrix that mode
  actually uses. For column-oriented matrices (`JITCScalarC` and siblings) the
  view also applies the swapped generation shape, so the dense form matches the
  matvec — the light kernels' `chunk_size` depends on `shape[1]`, which made the
  old direct materialization shape-inconsistent.
- **`numba` CPU kernels for the JITC CSR and `dt2t` paths.** `jits_csr_count` /
  `jits_csr_fill` and their `jitn_*` / `jitu_*` siblings, plus the fused
  `jitsmv_dt2t` / `jitnmv_dt2t` / `jitumv_dt2t` fill primitives, previously had
  CUDA-only backends; `.tocsr()` and the eligibility-trace operators now run on
  CPU.
- **Light-RNG helpers in the numba random utilities** — `light_rng_uniform01`,
  `light_rng_normal01`, and `get_numba_light_rng_funcs()`, the CUDA-compatible
  `(seed, row, col)` weight hashes and the njit dispatch table backing the
  kernels above. Listed in the *Utilities* API reference.
- **`matrix_mode` on the JITC CSR materialization entry points** (`jits_to_csr`,
  `jitn_to_csr`, `jitu_to_csr`, defaulting to `'mv'`).
- **jax 0.11.x is now a validated version (#182).** The numba XLA FFI bridge
  raises its validated ceiling (`_MAX_VALIDATED_JAX`) from `0.10` to `0.11`, so
  installing `brainevent` alongside jax 0.11 no longer emits the "untested jax"
  `RuntimeWarning`. jaxlib 0.11 reports the same `XLA_FFI_API` version (`0.3`) as
  0.10, meaning the hand-mirrored `ffi.h` struct layout is unchanged; the full
  test suite passes on jax 0.11.0 on both the CPU and CUDA backends. The
  `jax>=0.8.0` floor is unchanged.

### Fixed

- **`binary_csrmm` no longer aborts the CUDA context with `float64` weights
  (#188).** The CSRMM non-transpose block kernels stage one accumulator per
  `(strip, lane)` pair — 8 strips × 32 lanes — but requested only
  `8 * sizeof(ACC_T)` bytes of dynamic shared memory, a 32× under-request. The
  1 KiB overrun of the 32-bit instantiations goes unnoticed on sm_86 because the
  per-block shared-memory window is rounded up; `float64` needs 2 KiB and faults,
  so `binary_csrmm` with `float64` weights and `avg_nnz > 512` (where `nt_auto`
  selects the block kernel) died with `CUDA_ERROR_ILLEGAL_ADDRESS`. Fixed across
  26 instantiations in `binary_csrmm.cu` and `binary_indexed_csrmm.cu`.
- **CSRMM and JIT index arithmetic no longer wraps past `INT32_MAX` (#188).**
  The CSRMM kernels computed `B[indices[j] * n + c]` and `C[row * n + c]` in
  32-bit arithmetic; since `B` is usually a `bool`/`int8` event matrix, 2 GiB of
  allocation is enough to cross the boundary and read out of bounds. The JIT
  connectivity families had the same defect in
  `chunk_counts[row * n_chunks + chunk_id]`, reachable once the indexed buffer
  passes ~8.6 GB. Widened 30 CSRMM subscripts and 24 JIT chunk sites to
  `size_t`. Shared-memory subscripts with a literal `* 32` are deliberately
  unchanged — they are bounded by the block size.
- **Backend switches now take effect immediately (#187).**
  `XLACustomKernel.set_default`, `brainevent.config.set_backend`, and
  `clear_backends` invalidate JAX's dispatch and executable caches
  (`jax.clear_caches()`) whenever the effective setting changes. Previously,
  eager calls and warm `jax.jit` functions kept executing the previously selected
  backend. Note the invalidation is process-global: the next call of every jitted
  function recompiles.
- **`defjvp` rejects mismatched rule arity (#187).** Registering a number of JVP
  rules different from the primitive's number of inputs now raises `ValueError`
  at differentiation time instead of silently dropping trailing gradients
  (previously `zip` truncation produced wrong, silent results). A multi-result
  JVP rule returning a bare array instead of a sequence now raises `TypeError`.
  One latent in-tree mismatch (`binary_fcnmm_p`: four rules for three inputs) was
  corrected.
- **`vmap` over `numba.cuda` kernels computes correct results (#187).** Batched
  calls now execute one kernel launch per batch slice with the kernel's original
  launch configuration, instead of reusing the launch grid of the unbatched shape
  over folded buffers (which silently corrupted any kernel that couples rows,
  e.g. stencils and reductions). Kernels wrapped with an explicit `grid=` cannot
  be batched; combining `grid=` with `vmap_method=` raises `ValueError` at wrap
  time. Only one `vmap` level is supported: nested `vmap` now raises a clear
  error instead of returning uninitialized memory for all but the first slice.
- **Compilation-cache keys cover everything that affects codegen (#187).** The
  kernix (inline C++/CUDA) cache key now includes the resolved `FunctionSpec`s
  and the content of user-provided extra include headers (key schema v2 — old
  cache entries are recompiled once, not misused). The `numba` CPU FFI memo no
  longer keys on array shapes, so one kernel serves all shapes of the same dtype
  signature.
- **FFI target names are content-derived (#187).** CPU and CUDA numba kernels
  register under a fingerprint of the kernel's bytecode, constants, closure
  values, and referenced globals rather than a process-order counter, making
  `jax.export` artifacts stable across processes. Kernels whose content cannot be
  fingerprinted deterministically fall back to per-process counter names.
- Unknown, packed sub-byte (`S1`–`S4`, `U1`–`U4`, `F4E2M1FN`), and FP8 buffer
  dtypes now raise a descriptive `ValueError` instead of being reinterpreted as
  raw bytes; `bfloat16` is rejected explicitly on the numba paths. XLA FFI
  extension chains are walked fully, and FFI error objects are destroyed after
  use (#187).
- CUDA output buffers for kernels that accumulate are zero-filled on XLA's stream
  (previously uninitialized memory could leak into results). Transient CUDA probe
  failures no longer permanently disable the `numba.cuda` backend for the process
  (#187).
- Kernel construction/compile failures during lowering now raise
  `KernelCompilationError` (with the original exception as `__cause__` and the
  remaining registered backends listed); calling a kernel on a platform with no
  registered backend raises `KernelFallbackExhaustedError` naming the platforms
  that are registered. Both are exported from `brainevent` (#187).

### Performance

- **Restored the warp-per-row CSRMV tier (#188).** `float_csrmv.cu` documents a
  three-tier row mapping (thread / warp / block), but the three binary CSRMV
  dispatchers only had two — every row length from 16 to 512, the normal range
  for sparse neural connectivity, ran the thread-per-row kernel, where the 32
  lanes of a warp each walk a different row and every `indices[j]` load is
  uncoalesced. Measured on sm_86 (m = k = 65536, f32 hetero, bool spikes),
  thread vs warp: 0.088 vs 0.043 ms at `avg_nnz` 32, 0.209 vs 0.076 at 64, 0.950
  vs 0.277 at 256. Thresholds follow the crossovers: thread below 16, warp to
  512, block above.
- **Packed every one-warp-per-block launch into 256-thread grid-strided blocks
  (#188).** A block holds a scheduler slot regardless of its size, so
  `<<<m, 32>>>` wasted 7/8 of it. Applied to the CSRMV warp kernels (3.3× at
  `avg_nnz` 8, 2.5× at 32, parity from 128), the `float_csrmm` warp kernels
  (2.05× at 2, 1.19× at 64), and the `csr_slice_rows` / `dt2t` row-warp kernels.
  The last group is not a uniform win: it gains 2.5× below `avg_nnz` 32 and
  regresses ~20% near 512, which was taken deliberately because real sparse
  connectivity sits well below 256 non-zeros per row. No `<<<..., 32>>>` launch
  remains in the tree.

### Changed

- **JITC `numba` kernels rebuilt on the CUDA light-RNG walk (#179).** The dense,
  matvec, matmat, CSR, and `dt2t` generators across `_jit_scalar`, `_jit_normal`,
  and `_jit_uniform` now share the CUDA `light_rng_init_wpr` /
  `stationary_initial_q` initialization, lane strides, and chunking, and sample
  weights with the same `(seed, row, col)` hash, so `numba` and `cuda_raw`
  materialize bit-identical matrices. See the *Breaking changes* note above.
- **`CSR` / `CSC` validate their structure at construction (#179).** `indices`
  must be integral, non-negative, in bounds for the secondary axis, and are
  coerced to `int32`; `indptr` must be 1-D, `int32`/`int64`, of length *primary
  dimension + 1*, start at `0`, be monotonically non-decreasing, and end at
  `nnz`. Value checks are host-side and therefore skipped under tracers, where
  only the static dtype and shape invariants are enforced. Structure-preserving
  paths (`with_data`, `transpose`, `apply`, `tree_unflatten`, data-only binary
  ops) reuse the already-validated structure, so they add no host readback inside
  `jax.jit` / `jax.vmap`.
- **`FixedNumPerPre` / `FixedNumPerPost` coerce their connection indices to
  `int32`** (#179), matching the compressed-sparse families; bounds are still
  validated by the existing invalid-index check.
- **Re-registering an FFI target with different content now raises
  `KernelRegistrationError` on every platform (#187)** (including
  `load_cuda_inline(..., replace=True)` / `force_rebuild=True` with changed
  source). Live re-pointing of an already-registered XLA FFI target is not
  supported by JAX (CPU raises; CUDA silently keeps the old handler), so
  brainevent refuses deterministically instead of silently dispatching stale code
  — register under a new `name=` to iterate on a kernel within one process.
  Re-registration of *unchanged* source (e.g. `force_rebuild=True` twice) is an
  idempotent no-op: registration identity is the deterministic compilation cache
  key, not the compiler's output bytes.
- Registering a second primitive under an existing name emits a `UserWarning`
  (the new registration still wins, as before) (#187).
- **Duplicated internals consolidated (#183).** The dtype→CUDA-suffix table had
  31 verbatim copies across 22 files and now lives in `_op/util.py` as
  `dtype_suffix()` / `spike_suffix()` (the lenient `'_f32'` fallback is preserved,
  documented, and tested). The JIT families' `_normalize_chunk_size`,
  `_normalize_matrix_mode`, `_MV_STRIDE` / `_MM_STRIDE`, `_is_static_zero`,
  `_n_chunks`, and `_mode_infix` move to `_misc.py`, and `MatrixMode` to
  `_typing.py`. This duplication was the riskiest kind: `chunk_size` participates
  in the RNG stream keying, so a divergent default would not raise — it would
  silently make one operator draw a different connectivity matrix than its
  siblings.
- **CSR binary task capacity is single-sourced (#179).** The host-side workspace
  sizing moved out of `_csr/main.py` into `hybrid_config.hybrid_task_capacity`,
  the same function that emits the kernel's compile flags.
- The three `_jit_uniform` FFI module names are prefixed `jit_uniform_*` to match
  `_jit_scalar` and `_jit_normal` (#185); the registry is process-global and
  unprefixed names risked a `KernelRegistrationError` clobber. The
  `XLACustomKernel` primitive names are deliberately unchanged.
- **`CONTRIBUTING.md` rewritten (#182).** It previously described *BrainPy* and
  linked to a page that returns HTTP 404. It is now a self-contained `brainevent`
  guide covering development setup, the test/mypy/pre-commit gates, docs builds,
  code style, the pull request checklist, and GPU kernel contributions.
- **`SECURITY.md` rewritten (#182).** Vulnerability reports now go through GitHub
  private vulnerability reporting or email instead of public issues, and the
  policy documents supported versions, response targets, and the trust boundary
  around the runtime C++/CUDA compilation APIs (`load_cpp_inline`,
  `load_cuda_inline`, and friends).
- **`CODE_OF_CONDUCT.md` upgraded** from Contributor Covenant 2.1 to 3.0 (#182).
- **`.gitattributes` expanded** to cover the header, reStructuredText, notebook,
  YAML, TOML and image file types actually present in the tree, with
  language-aware diff drivers, explicit binary markers, GitHub
  language-statistics hints, and `export-ignore` rules for development-only
  infrastructure (#182).

### Removed

- **The `brainevent.pararnn` subpackage (#177).** The parallel-RNN training
  module — diagonal GRU/LSTM cells, the Newton solver, the parallel-prefix
  reduce, and their fused CUDA kernels — is deleted along with its tests and
  benchmark. It was never re-exported from `brainevent/__init__.py` and nothing
  else in the package imported it, so the top-level API is unaffected;
  `import brainevent.pararnn` no longer resolves.
- **154 unreachable CUDA entry points (#185, #188).** Every `// @BE` annotation
  costs a generated XLA FFI wrapper, an nvcc compile, and a registration at first
  lowering, whether or not Python can name it. Two reachability passes removed
  102 and then 52 entry points — the explicit `_nt_thread` / `_nt_warp` /
  `_nt_block` and `t_warp` CSR families, the `csr_slice_rows` tier wrappers, the
  `binary_fcnmm_araw_*` family, the float `binary_fcnmv_scatter_*` variants, and
  the `dt2t` tier wrappers. Device kernels reachable through an `_auto`
  dispatcher were kept; the genuinely orphaned ones went with their wrappers,
  which also retired a below-sm_70 compile trap (`atomicAdd` called directly on
  `__half*` / `__nv_bfloat16*` instead of the arch-guarded helpers).
- **Orphan headers and dead helpers (#185, #183).**
  `include/brainevent/attrs.h` (a self-declared placeholder) and
  `include/curand_common.h` (no `.cu` file uses cuRAND) are deleted, along with
  the unused `cuda_common.h` symbols `warp_reduce_max/min_f32/f64` and `ACC_T_*`.
  On the Python side, nine never-called `_misc.py` helpers (~412 lines: the
  block-sparse subsystem, `_coordinate_index_dtype`, and the `is_known_type`
  duplicate), the never-registered `_csrmv_dt2t_transpose_rule`, the phantom
  `'SRAW_MM_kernel'` backend string, and 24 unused imports are removed.

### Internal

- **Every test is now co-located with the module it tests (#184, #186).** Rule 11
  of `AGENTS.md` — each module `foo.py` keeps its tests in a sibling
  `foo_test.py`, no `tests/` directory and no `test_*.py` prefix — is applied to
  the remaining violations: `_csr/test_util.py` (which matched pytest's default
  collection glob) is renamed `_csr/_test_util.py`, and eleven orphan test files
  are merged or split into their target modules. The only shipping-code change is
  that the `__getattr__` deprecation shim moves from `__init__.py` to a new
  `brainevent/_deprecation.py`, storing rename targets as name strings resolved
  against a caller-supplied namespace rather than live objects; public behaviour
  is unchanged. Three module-level `pytestmark = pytest.mark.slow` declarations
  became per-item decorators, which would otherwise have dropped 152 fast tests
  out of the default lane.
- `CLAUDE.md` is renamed `AGENTS.md`, with a `CLAUDE.md` stub importing it for
  backward compatibility (#181).
- Bumped `mypy` from 2.1.0 to 2.3.0 (#175).
- Test-suite fixes for the new CSR initialization module (#180).


## [0.1.2] - 2026-07-03

A consolidation release. Three threads land together: the `DT2T` / `DT_to_T`
naming convention is folded into a single, consistently-cased `dt2t` name;
batched (`mm`) variants of the `dt2t` operators are added for D-RTRL
eligibility traces; and the GPU cuSPARSE SpMV/SpMM backends are consolidated
under one `cusparse` name. Alongside these, several GPU-only autodiff and
output-shape defects in the event-driven CSR and fixed-connection-number
kernels are fixed.

**Requirements:** unchanged from `0.1.1` — Python ≥ 3.11, `jax` ≥ 0.5.0,
`brainunit` ≥ 0.0.8, `numpy`, `absl-py`.

### ⚠️ Breaking changes & migration

No compatibility aliases are kept for this release — update call sites
directly:

| Old name | New name |
| --- | --- |
| `csrmv_DT2T` / `cscmv_DT2T` / `csrmv_DT2T_p` | `csrmv_dt2t` / `cscmv_dt2t` / `csrmv_dt2t_p` |
| `jitn_DT2T` / `jits_DT2T` / `jitu_DT2T` | `jitnmv_dt2t` / `jitsmv_dt2t` / `jitumv_dt2t` |
| `fcnmv_DT2T` | `fcnmv_dt2t` |
| `DataRepresentation.DT_to_T` / `DT_to_T_transposed` (and every backend override on `CSR`, `CSC`, `FixedNumPerPost`, `JITCScalar*`, `JITCNormal*`, `JITCUniform*`) | `.dt2t` / `.dt2t_transposed` |
| `jitn_DT2T_fill_p` / `jits_DT2T_fill_p` / `jitu_DT2T_fill_p` / `jitn_csr_fill_p` / `jits_csr_fill_p` / `jitu_csr_fill_p` | removed from the public API (see _Removed_ below) |
| `binary_csrmv` / `binary_csrmm` GPU backend `'JAX_cusparse'` | `'cusparse'` |
| `binary_csrmv` / `binary_csrmm` GPU backend `'BCOO_cusparse'` | removed — use `'cusparse'` or the default `'cuda_raw'` |

### Added

- Batched (`mm`) variants of the per-synapse `dt2t` operators, implementing
  the batched `Dᵗ εᵗ⁻¹` term of the D-RTRL eligibility-trace update
  `εᵗ ≈ Dᵗ εᵗ⁻¹ + diag(D_fᵗ) ⊗ xᵗ`. Both operands carry a shared leading
  batch axis: `y` holds the per-neuron factor `Dᵗ` with shape
  `(n_batch, n_hidden)` and the weight operand holds the per-synapse trace
  `εᵗ⁻¹` with shape `(n_batch, ...)`.
  - `csrmm_dt2t` / `cscmm_dt2t` / `csrmm_dt2t_p` — CSR/CSC layouts;
    `w` is `(n_batch, nse)` and the output matches `w`. The primitive ships
    `numba` (CPU), `cuda_raw` (GPU, default; batched row-thread/row-warp/
    nz-thread kernels auto-dispatched on `avg_nnz`, non-transpose path), and
    `jax_raw` (CPU/GPU/TPU) kernels plus JVP rules.
  - `fcnmm_dt2t` — fixed-connection-number (ELL) layout; `weights` is
    `(n_batch, rows, n_conn)` (or a size-1 homogeneous value) and the
    output is `(n_batch, rows, n_conn)`. Pure JAX, fully differentiable.

### Changed

- **`DT2T` renamed to `dt2t` across the public API**, and the JIT-connectivity
  variants additionally gain an `mv` infix matching their `jitnmv`/`jitsmv`/
  `jitumv` siblings. Every function using the `DT2T` naming convention —
  `csrmv_DT2T`, `cscmv_DT2T`, `csrmv_DT2T_p`, `fcnmv_DT2T` — is now spelled
  with the lowercase `dt2t` suffix; `jitn_DT2T` / `jits_DT2T` / `jitu_DT2T`
  become `jitnmv_dt2t` / `jitsmv_dt2t` / `jitumv_dt2t`. Purely a rename;
  behavior is unchanged.
- **`DataRepresentation.DT_to_T` / `DT_to_T_transposed` renamed to `.dt2t` /
  `.dt2t_transposed`.** These are the per-synapse `y`-to-`W`-shaped
  conversion methods declared on the base `DataRepresentation` contract and
  overridden by every concrete representation that supports them directly
  (`CSR`, `CSC`, `FixedNumPerPre`, `FixedNumPerPost`, `JITCScalarR`/`C`,
  `JITCNormalR`/`C`, `JITCUniformR`/`C`); the `JITCMatrix` base class's
  `UnsupportedOperationError` fallback is renamed identically. Purely a
  rename; behavior and signatures are unchanged.
- **GPU cuSPARSE backend for `binary_csrmv` / `binary_csrmm` renamed
  `'JAX_cusparse'` → `'cusparse'`.** The `jax.experimental.sparse`-backed
  SpMV/SpMM kernels are now selected with `backend='cusparse'`. The default
  GPU backend remains `'cuda_raw'`, so code that does not pin a backend is
  unaffected.

### Removed

- **`*_fill_p` fill-primitive exports.** `jitn_csr_fill_p`, `jits_csr_fill_p`,
  `jitu_csr_fill_p`, `jitnmv_dt2t_p`, `jitsmv_dt2t_p`, and `jitumv_dt2t_p`
  (renamed from `jitn_DT2T_fill_p` / `jits_DT2T_fill_p` / `jitu_DT2T_fill_p`)
  are no longer re-exported from `brainevent.jit_normal`/`jit_scalar`/
  `jit_uniform` or top-level `brainevent`. They were internal
  `XLACustomKernel` primitives backing `jitnmv_dt2t`/`jitsmv_dt2t`/
  `jitumv_dt2t` and `.tocsr()`, never meant to be called directly; they
  remain defined in their respective submodules.
- **`'BCOO_cusparse'` GPU backend for `binary_csrmv` / `binary_csrmm`.** The
  redundant BCOO/BCSR-based cuSPARSE kernel path is removed; the equivalent
  `jax.experimental.sparse` path remains available as `backend='cusparse'`.

### Fixed

- **Gradients of `binary_csrmv` / `binary_csrmm` no longer fail on GPU-only
  backends.** The autodiff (JVP / transpose) rules form tangents and
  cotangents with the *float* `csrmv` / `csrmm` primitive while forwarding the
  binary primitive's backend name; a GPU-only backend such as `'cusparse'` is
  not registered on the float primitive, so the backward pass raised
  `KernelFallbackExhaustedError`. The rules now fall back to automatic backend
  selection whenever the float primitive cannot service the requested backend,
  leaving `'cuda_raw'` / `'jax_raw'` / `'numba'` behaviour unchanged.
- **`binary_fcnmm` returns its documented logical shape on `cuda_raw`.** With
  `transpose=True` on the `cuda_raw` backend the high-level wrapper leaked the
  kernel's internal "batch-first" `(n, num_post)` layout instead of the
  documented `(num_post, n)` shape that every other backend already returns.
  The wrapper now normalises the output, matching the dense reference and the
  `jax_raw` path.

## [0.1.1] - 2026-06-18

A maintenance release focused on the correctness and cross-version compatibility
of the JAX custom-operator / FFI layer. There are no public API changes and no
new deprecations; code written against `0.1.0` runs unchanged.

**Requirements:** unchanged from `0.1.0` — Python ≥ 3.11, `jax` ≥ 0.5.0,
`brainunit` ≥ 0.0.8, `numpy`, `absl-py`.

### Fixed

- **Hardened the JAX custom-op / FFI layer against silent wrong answers and
  process crashes (#164).** An audit of `brainevent/_op` and the C++/CUDA FFI
  headers (`brainevent/include`) fixed ~30 defects, most of which produced
  silently-incorrect output or killed the host process instead of raising a
  clean Python error. Notable fixes:
  - numba CPU/CUDA callbacks no longer swallow exceptions and return a NULL
    `OkStatus` (which left the output buffer uninitialized); they now build a
    real `XLA_FFI_Error*` so JAX raises.
  - `fp16` / `bf16` / `complex` dtypes are handled via raw byte-views and
    `ml_dtypes.bfloat16` instead of indexing a `None` entry in the dtype map.
  - The GPU callback binds the XLA-assigned device before allocating device
    arrays and streams, closing a multi-GPU data race.
  - `BE_CHECK` / `BE_CUDA_CHECK` raise C++ exceptions that propagate as
    `xla::ffi::Error` rather than calling `abort()` and sending `SIGABRT` to the
    host process.
  - FFI targets are memoized per `(kernel, shapes, dtypes, platform, launch
    config)` instead of being re-registered on every call, and the compile cache
    key now incorporates header byte-contents, the jaxlib version, and the
    include paths so any header edit triggers a rebuild.
- **Corrected `indptr` and CSC construction (#166).** Fixes index-pointer and
  CSC building along with related dtype handling, covered by new regression
  tests.
- **numba FFI bridge now works on `jax`/`jaxlib` 0.7–0.9, not only 0.10+ (#167).**
  The XLA FFI metadata handshake reported a hardcoded API version (`0.3`), which
  only the jaxlib bundled with `jax` 0.10+ accepts. Older jaxlib builds advertise
  a lower framework version (`0.1` for 0.7/0.8, `0.2` for 0.9) and rejected every
  numba CPU/`numba_cuda` kernel registration with an
  `INVALID_ARGUMENT … incompatible API version` error, failing ~180 tests on
  those versions. The bridge now detects the installed jaxlib's FFI API version
  from its bundled `xla/ffi/api/c_api.h` header and reports that, so registration
  succeeds across the supported `jax >= 0.5` range.
- **Restored compatibility with newer JAX (#168).** Recent JAX removed the
  public `jax.interpreters.batching.not_mapped` symbol, breaking the
  unpinned-JAX CI job with an `AttributeError`. The all-unbatched branch of
  `general_batching_rule` now returns a bare `None` batch dimension, which every
  supported JAX (0.7.2+) treats identically.
- **Aligned the JITC test suite with the `saiunit` ≥ 0.4 unit contract (#165).**
  `saiunit` ≥ 0.4 correctly rejects a unit-bearing relative tolerance; the
  JIT-connectivity unit tests now pass `rtol` as a dimensionless value and keep
  the physical unit only on `atol`, matching the documented `allclose` contract.

### Internal

- Bumped `codecov/codecov-action` from 6 to 7 (#163).

## [0.1.0] - 2026-06-07

First stable feature release of `BrainEvent` on PyPI. It consolidates the
event-driven data structures (binary / bit-packed / compact events; `CSR` / `CSC`,
fixed-number connectivity, and just-in-time connectivity matrices) behind a
single, uniform API, ships inline type information, and retires the legacy names
accumulated during the `0.0.x` series.

> **Not to be confused with the historical `V0.1.0` git tag** (2025-05-02), which
> was tagged on GitHub but never published to PyPI. The PyPI line ran
> `0.0.1.postN` → … → `0.0.7`; this `0.1.0` is the first `0.1.0` distributed on
> PyPI. See the `[V0.1.0]` section below for the historical note.

**Requirements:** Python ≥ 3.11, `jax` ≥ 0.5.0, `brainunit` ≥ 0.0.8, `numpy`,
`absl-py`.

### ⚠️ Breaking changes & migration

This release standardizes naming, but **retains a backward-compatibility shim** so
every public name exported by v0.0.7 stays importable (see _Deprecated_ below).
Renamed symbols forward to their replacement with a `DeprecationWarning`; names
whose underlying functionality was removed raise an `AttributeError` that names the
replacement. Recommended updates:

| Deprecated / changed name | Replacement / migration |
| --- | --- |
| `EventArray` | `BinaryArray` |
| `JITCHomoR` / `JITCHomoC` | `JITCScalarR` / `JITCScalarC` |
| `FixedPostNumConn` / `FixedPreNumConn` | `FixedNumPerPre` / `FixedNumPerPost` |
| `FixedNumConn.to_csr` / `to_csc` / `to_dense` | `tocsr` / `tocsc` / `todense` |
| `csr_on_pre`, `csr2csc_on_post`, `dense_on_pre`, `dense_on_post` | `update_csr_on_binary_pre`, `update_csc_on_binary_post`, `update_dense_on_binary_pre`, `update_dense_on_binary_post` |
| `EllLayout` / `CscLayout` | (removed — use the canonical representations) |
| `COO` sparse class & operators | `CSR` / `CSC` (+ `coo2csr` and the `*_index` helpers) |
| `CSC.__getitem__(i)` → column `i` | now returns **row** `i`; use `csc.transpose()[i]` or `csc.todense()[:, i]` for the old result |
| `JITCScalar*` / `JITCNormal*` / `JITCUniform*` `.fromdense` / `yw_to_w` / `update_on_*` | materialize with `.tocsr()` first, then operate |

`import brainevent` no longer pulls in `brainstate`.

### Added

- **Uniform common-API contract on `DataRepresentation`**: every concrete data
  representation now exposes (or deliberately refuses) a single conversion and
  neural-plasticity surface — `fromdense`, `todense`, `tocoo`, `tocsr`, `tocsc`,
  `yw_to_w`, `yw_to_w_transposed`, `update_on_pre`, `update_on_post`. The base
  class declares stubs so a missing override fails loudly rather than silently
  inheriting an unrelated implementation (#161).
- **Format conversions** `tocsr` / `tocsc` / `tocoo` for `CSR`, `CSC`,
  `FixedNumPerPre`, `FixedNumPerPost`, and the JIT-connectivity matrices (the
  latter materialize eagerly via `tocsr` and delegate the rest). CSR/CSC
  conversions are `jax.jit`-safe (#153, #161).
- **`FixedNumPerPre.fromdense` / `FixedNumPerPost.fromdense`**: build a
  fixed-num-connection matrix from a dense array. With `num_conn=None` the dense
  matrix must have a uniform per-row (per-column) non-zero count; passing
  `num_conn` pads short rows with in-range zero-weight sentinels and raises
  `ValueError` on overflow. Physical units are preserved (#161).
- **Sparse row slicing** for `CSR`, `CSC`, `FixedNumPerPre`, and `FixedNumPerPost`:
  a dense `__getitem__` returning row(s) of the logical matrix `W` with full NumPy
  index semantics (`int` / `list` / `tuple` / `array` / Python `slice`, negative-index
  wrapping, concrete out-of-bounds raising `IndexError`), plus a sparse
  `slice_rows(index)` returning `W[rows, :]`
  (`CSR`→`CSR`, `CSC`→`CSC`, `FixedNumPerPre`→`FixedNumPerPre`, `FixedNumPerPost`→`CSR`).
  `FixedNumPerPre.slice_rows` is `jax.jit`-safe; the other `slice_rows` paths have a
  data-dependent number of non-zeros and must run outside `jax.jit` (#145).
- **`UnsupportedOperationError`** (subclass of `BrainEventError`): raised when an
  operation is structurally meaningless for a representation, distinct from
  `NotImplementedError`. The JIT-connectivity matrices (`JITCScalar*`,
  `JITCNormal*`, `JITCUniform*`) raise it for `fromdense`, `yw_to_w`,
  `yw_to_w_transposed`, `update_on_pre`, and `update_on_post`, pointing callers
  to `.tocsr()` for a materialized, plastic representation (#161).
- **PEP 561 inline type information**: ships a `py.typed` marker so downstream
  type checkers consume `brainevent`'s annotations. Public-API type hints and
  NumPy-style docstrings were completed across the package, guarded by a mypy
  CI ratchet (#151).

### Changed

- **`FixedNumConn` conversion methods renamed to the no-underscore canonical
  form** (scipy / `saiunit` convention): `to_csr` → `tocsr`, `to_csc` → `tocsc`,
  `to_dense` → `todense`. **Breaking** — no aliases are kept (#148, #161).
- **`CSC.__getitem__` now returns row `i` of `W`** (NumPy semantics) instead of
  column `i`. **Breaking** for code relying on the previous column-indexing
  behavior (#145).
- **`brainstate` dropped from the core import path**: importing `brainevent` no
  longer imports `brainstate`, removing it as an implicit runtime dependency of
  the core package (#159).
- **Documentation reorganized into the Diátaxis structure** (tutorials / how-to /
  reference / explanation); the README was updated to match the current public
  API (#149, #152, #155).
- **Internal CSR / JIT kernel layout**: `_jit_conn_csr` split into per-distribution
  submodules, with JIT-matrix `.tocsr()` backed by dedicated CPU / CUDA operators
  (#153, #160).

### Deprecated

- **Backward-compatibility shim for every v0.0.7 public name.** A module-level
  `__getattr__` keeps the entire v0.0.7 import surface resolvable. Renamed symbols
  emit a `DeprecationWarning` and forward to their replacement (slated for removal
  in a future major release):
  `EventArray` → `BinaryArray`;
  `JITCHomoR` / `JITCHomoC` → `JITCScalarR` / `JITCScalarC`;
  `FixedPostNumConn` / `FixedPreNumConn` → `FixedNumPerPre` / `FixedNumPerPost`;
  `csr_on_pre` / `csr2csc_on_post` / `dense_on_pre` / `dense_on_post` → the
  corresponding `update_*_on_binary_*` functions. Names whose functionality was
  removed — the `COO` class & operators, the `bitpack_` / `compact_` FCN kernels,
  and `EllLayout` / `CscLayout` — raise an `AttributeError` that names the
  replacement instead of failing silently.

### Removed

- **`COO` sparse format class and its operators** removed; accessing them now
  raises a guided `AttributeError`. Use `CSR` / `CSC` together with the `coo2csr`
  helper and the `*_index` conversion utilities (`csr_to_coo_index`,
  `coo_to_csc_index`, `csr_to_csc_index`, `csc_to_csr_index`) for index
  manipulation (#124).
- **Explicit `bitpack_` / `compact_` FCN kernels** removed; they were unified into
  `fcnmv` / `fcnmm`, which dispatch on the input event type. Wrap spikes with
  `BitPackedBinary` / `CompactBinary` and call `fcnmv` / `fcnmm`.
- **`FixedNumConn.to_csr` / `to_csc` / `to_dense`** (added and renamed within the
  0.1.0 cycle, never shipped in a release) standardized to `tocsr` / `tocsc` /
  `todense` (#148, #161).
- **cuSPARSE-based CSR SpMV / SpMM kernel implementations** removed in favor of
  the native CUDA / JAX kernel paths (internal; no public-API change).

## [0.0.7] - 2026-03-12

### Added

- **CUDA kernel compilation pipeline (`cuda_raw` backend)**: Native nvcc-based compilation system. Compile `.cu` files on-the-fly with source-hash caching, automatic XLA FFI registration, and multi-dtype dispatch (f16, bf16, f32, f64). Key APIs: `load_cuda_file`, `load_cuda_inline`, `load_cuda_dir`, `load_cpp_file`, `load_cpp_inline` (#88)
- **BitPacked binary event representations**: `BitPackedBinary` compresses 32 spike values into a single uint32 word (32x memory reduction). `CompactBinary` combines bitpacking with stream compaction to skip inactive rows in scatter kernels. Factory methods: `BitPackedBinary.from_array(x)`, `CompactBinary.from_array(x)`, and standalone `bitpack()` utility (#97)
- **BitPack FCN kernels**: `bitpack_binary_fcnmv`, `bitpack_binary_fcnmm`, `compact_binary_fcnmv`, `compact_binary_fcnmm` with both Numba CPU and CUDA GPU backends for event-driven matmul on packed spike representations (#97)
- **Parallel RNN training (`brainevent.pararnn`)**: O(log T) parallel training via Newton's method and parallel prefix reduction. Includes `parallel_rnn()` single-function API, `AutoRNNCell` with automatic Jacobian structure detection (diagonal, block-diagonal, dense), pre-built cells (`GRUDiagMH`, `LSTMCIFGDiagMH`), fused CUDA kernels for GRU/LSTM forward and backward passes, and configurable Newton solver (#85)
- **Warp kernel support** for CSR matrix-vector multiplication and various binary/sparse operations across COO, CSR, Dense, and FCN modules (#86)
- **Shared CUDA headers** (`brainevent/include/`): `common.h` (`BE::Tensor`, `BE::DType`, error-check macros), `cuda_common.h` (warp reductions, dtype macros, atomics), `dispatch.h` (type dispatch macros) for consistent CUDA kernel development
- **CUDA compilation diagnostics**: `print_diagnostics()`, `get_cache_dir()`, `set_cache_dir()`, `clear_cache()` for cache management; `CompiledModule`, `register_ffi_target`, `list_registered_targets` for FFI target management
- Tutorials for custom GPU operators with Warp and Numba CUDA (#83)

### Changed

- **CUDA raw as default GPU backend**: All operations (COO, CSR, Dense, FCN, JIT*) now default to `cuda_raw` backend on GPU, with automatic fallback to numba/pallas when CUDA is unavailable (#94)
- **Namespace migration**: `brainevent.kernix` namespace moved into `brainevent._op` and re-exported directly under `brainevent.*` (e.g., `brainevent.load_cuda_file`). Old `kernix` namespace removed (#96)
- **Backend rename**: `"tvmffi"` backend renamed to `"cuda_raw"` throughout the codebase (#87, #96)
- **Versioned cache directory**: Compiled kernel cache moved from `~/.cache/brainevent/` to `~/.cache/brainevent/<version>/` to prevent cross-version incompatibilities
- **FCN kernel launch optimization**: Scatter/gather kernels switched from block-per-row (`<<<n_pre, 256>>>`) to thread-per-row (`<<<ceil(n_pre/256), 256>>>`) strategy for moderate n_conn (33–512), yielding up to 6.4x speedup on COBA benchmarks (#84, #97)
- **FCN interface streamlining**: Unified `fcnmv`/`fcnmm` dispatch to optimal kernel based on input type (dense, bitpacked, or compact) (#96)
- **JAX >= 0.9.1 compatibility**: Added JAX Zero init helper and refactored JVP utilities for forward compatibility (#93)
- **JIT/CSR CUDA module splitting**: Reorganized CUDA kernel files for JIT and CSR operations into separate modules with updated Warp kernel implementations (#86)

### Removed

- `sparse_float` module and all related operations
- `IndexedBinary1d`, `IndexedBinary2d`, `IndexedSpFloat1d`, `IndexedSpFloat2d` classes (replaced by bitpack/compact representations)
- `brainevent.kernix` namespace (absorbed into `brainevent._op`, re-exported at top level)
- `ell_mv` function (superseded by FCN operations)

### Fixed

- **Binary FCN CUDA kernel correctness**: Fixed kernel launch parameter issues causing incorrect results in scatter/gather operations (#87)
- **Warp tile operation bug in JIT modules**: Cooperative tile ops produced diagonal-like output when launch dimensions < 32; replaced with scalar loops (#86)
- **CSR matrix-vector multiplication tolerance**: Enhanced assertion tolerance for numerical stability in tests

## [0.0.6] - 2026-02-14

### Added

- **`DataRepresentation` base class** with buffer registry for mutable named state on sparse matrices (`register_buffer`, `set_buffer`, `buffers`), plus `JITCMatrix` with full operator overloading (`__mul__`, `__add__`, `apply`, `apply2`, etc.) (#81)
- **CSR/CSC row slicing** via `csr_slice_rows` with full autodiff support (JVP, transpose, batching) and three backends (numba, warp, pallas); enables `csr[row_indices]` and `csc[col_indices]` indexing (#80)
- **SDDMM helpers** (`sddmm_indices`, `sddmm_coo_indices`, `sddmm_bcoo`) for Sampled Dense-Dense Matrix Multiplication built on `jax.experimental.sparse` (#75)
- **Primitive registry** (`get_registry`, `get_primitives_by_tags`, `get_all_primitive_names`) with automatic registration of all `XLACustomKernel` instances (#65)
- **User backend configuration** (`brainevent/config.py`) with JSON persistence, per-primitive default backend selection, Numba threading config, and LFSR algorithm selection (#65, #74)
- **CLI tool** (`brainevent benchmark-performance`) for automated benchmarking across backends with tabular output and automatic optimal-default persistence (#65)
- **Configurable LFSR RNG** for both Numba (`_numba_random.py`) and Pallas (`_pallas_random.py`) with three algorithm families: LFSR88 (~2^88 period), LFSR113 (~2^113 period), LFSR128 (~2^128 period) (#74)
- **TPU backend support** for CSR operations (#72)
- **Event representation classes**: `IndexedBinary1d/2d`, `IndexedSpFloat1d/2d` for indexed subsets of events, with `binary_array_index()` extraction function
- **Fixed-connection matmul helpers** (`binary_fcnmv/mm`, `fcnmv/mm`) and JITC matmul helpers for scalar/normal/uniform connectivity (#61)
- **`namescope` JAX decorator** for per-backend JIT compilation caching (#62)
- **Custom error types**: `KernelNotAvailableError`, `KernelCompilationError`, `KernelFallbackExhaustedError`, `KernelExecutionError`
- Tutorial on BinaryArray usage and optimization techniques (#64)

### Changed

- **Major codebase restructuring**: flat modules reorganized into coherent subpackages (`_coo/`, `_csr/`, `_dense/`, `_fcn/`, `_jit_scalar/`, `_jit_normal/`, `_jit_uniform/`, `_event/`) (#59, #69)
- **Consistent function naming convention** across all operations: `binary_*mv/mm`, `*mv/mm`, `update_*_on_binary_pre/post`, with `_p` suffix for raw primitives (#62)
- **`EventArray` renamed to `BinaryArray`** across the entire codebase (backward-compatible alias retained)
- **JITC class renames**: `JITCHomoR/C` → `JITCScalarR/C`; module renames `_jitc_homo` → `_jit_scalar`, `_jitc_normal` → `_jit_normal`, `_jitc_uniform` → `_jit_uniform`
- **Pallas RNG class renames**: `LFSR88RNG` → `PallasLFSR88RNG`, `LFSR113RNG` → `PallasLFSR113RNG`; new factory `PallasLFSRRNG(seed)`
- **Plasticity function renames**: `csr_on_pre` → `update_csr_on_binary_pre`, `coo_on_pre` → `update_coo_on_binary_pre`, etc. (backward-compatible aliases for CSR/dense variants)
- **Configuration system**: replaced `_config.py` singleton with `config.py` module using JSON file persistence
- `XLACustomKernel` enhanced with `def_tags()`, `def_benchmark_data()`, `benchmark()`, `available_backends()`, `set_default()`, and `KernelEntry` dataclass
- `csrmv_yw2y` moved to its own module `_csr/yw2y.py` (#79)
- Unified sparse-float dense matmul operations across all formats (#77)
- Project description updated to "Enabling Event-driven Computation in CPU/GPU/TPU"
- Added Python 3.14 support; dropped Python 3.10 from classifiers
- Core dependency `jax>=0.5.0` now explicitly required

### Fixed

- **Pallas GPU `binary_densemm` kernel corruption**: `pl.ds()` out-of-bounds reads when `block_dim > m` corrupted adjacent GPU memory; fixed with scalar `pl.program_id()` indexing and `jnp.where` instead of `jax.lax.cond` (#71)
- **Warp tile operation bug**: cooperative tile ops (`tile_load`, `tile_store`, `tile_atomic_add`) produced diagonal-like output when launch dimensions < 32 threads; replaced with scalar loops in `_jit_normal/float.py` (#71)
- **Backend passthrough in AD rules**: JVP/transpose/batching rules now correctly forward `backend=` parameter to `*_p_call()` functions, preventing silent use of wrong backend for tangent computation (#72)
- Fixed-connection matmul return values (#62)
- Bool-to-float conversion added in `binary_densemm_p_call` before passing to primitive (#71)

### Removed

- `BlockCSR` class and `_block_csr` module
- `BlockELL` class and `_block_ell` module
- `BaseArray`, `BinaryArrayIndex`, `MaskedFloat`, `MaskedFloatIndex` classes (replaced by new event representations)
- `GPUKernelChoice`, `pallas_kernel`, `warp_kernel` from `_op`
- `_primitives.py` module (replaced by `_registry.py`)

## [0.0.5] - 2025-12-25

### Added
- SDDMM (Sampled Dense-Dense Matrix Multiplication) functionality with COO indices
- Numba FFI backend for CPU custom kernels (#56)
- Warp FFI backend for GPU custom kernels (#56)
- STDP (Spike-Timing-Dependent Plasticity) tutorial documentation (#53)

### Changed
- Refactored package layout and module organization (#56)
- Updated package structure for improved modularity
- Refactored binary and float implementation modules

### Removed
- Original BrainPy content that was deprecated (#55)

### Fixed
- Updated image source in README to use raw.githubusercontent.com for proper display

## [0.0.4] - 2025-08-07

### Added
- Centralized primitives registry module for managing JAX primitives (#45)
- BlockCSR class with matrix multiplication, transpose, and other methods (#42, #47)
- Synaptic weight update operations for sparse matrices in COO, CSR, and CSC formats (#44)
- Sparse indexed arrays: `BinaryArrayIndex` and `MaskedFloatIndex` classes (#43)
- `__hash__` method to ArrayBase for supporting hashable arguments (#46)
- Weighted sparse matrix-vector multiplication `csrmv_yw2y` for CSR/CSC (#41)
- Diagonal position handling and updates for CSR/CSC matrices (#40)
- CSR/CSC sparse solve operations (#36)
- Support for warp-lang 1.9.0+ (#52)
- Daily CI workflow for improved testing coverage (#27)

### Changed
- Refactored BaseArray from classes to pure functions (#43)
- Updated BlockCSR methods for improved clarity and performance (#47)
- Enhanced type hints throughout the codebase (#27)
- Improved weight and dtype checking with relaxed test tolerances (#35, #37)
- Updated EINet class to use brainpy and braintools
- Updated logo and branding (#50)

### Fixed
- CSR solve test tolerances for numerical stability (#37)
- CI configuration to use development requirements for CPU installation

## [V0.1.0] - 2025-05-02 — GitHub tag only, never published to PyPI

> **Historical note:** The `V0.1.0` git tag was published on GitHub on 2025-05-02
> but was **never released to PyPI**. The PyPI distribution line continued as
> `0.0.1.postN` → `0.0.2` … `0.0.7`; the first `0.1.0` published to PyPI is the
> entry dated 2026-06-07 at the top of this file. This section is retained for
> historical accuracy.

### Added
- Just-In-Time Connectivity (JITC) matrix operators for CSR format (#18)
  - `JITCHomoR`, `JITCHomoC`: Homogeneous weight matrices
  - `JITCNormalR`, `JITCNormalC`: Normal distribution weight matrices
  - `JITCUniformR`, `JITCUniformC`: Uniform distribution weight matrices
- Pallas kernel implementations for GPU/TPU backends (#28, #30)
- Tiled Pallas kernels for JITC operators (#30)
- JVP/transpose rules for JITC `todense()` operations on random matrices (#29)
- Fixed connection number matrix operations (#25, #31)
  - `FixedPostNumConn`: Fixed number of post-synaptic connections
  - `FixedPreNumConn`: Fixed number of pre-synaptic connections
- BinaryArray and MaskedFloat classes with optimized dense/sparse operations (#34)
- Event-driven dense matrix operations (#24)
- COO (Coordinate) sparse matrix implementation with spmv and spmm operators (#7, #15)
- CSR (Compressed Sparse Row) and CSC (Compressed Sparse Column) implementations (#26)
- Load-balanced CSR/CSC classes (`CSR_LB`, `CSC_LB`) for improved performance (#11)
- Lazy-loading for 'nn' submodule (#16)
- Enhanced CSR implementation with Pallas and improved benchmarks (#26)

### Changed
- Unified kernel API with direct functions instead of classes (#33)
- Unified configuration management with Config singleton (#32)
- Improved GPU/TPU backend selection for JITC operators (#28)
- Refactored COO and CSR implementations with new type aliases for readability (#14)
- Integrated general batching rule for all operator implementations (#13)
- Enhanced BinaryArray with additional built-in functions (#5, #24)
- Restructured brainevent module documentation (#21)
- Improved code formatting and replaced deprecated references (#22)

### Added - Infrastructure
- Compatibility layer for JAX version handling and custom call registration (#12)
- Development dependencies: absl-py for enhanced functionality
- DOI badge from Zenodo (10.5281/zenodo.15324450)

### Removed
- Deprecated code for improved JAX compatibility (#19)
- Unnecessary files from project structure

### Fixed
- Event handling and linear computation for improved performance and readability (#17)
- Updated documentation and CI configuration (#20)

## [0.0.1] - Initial Release

### Added
- Initial project structure and setup
- Basic CSR matrix operations
- CSR float tests
- CSRMM (CSR Matrix-Matrix multiplication) VJP and JVP rules (#1)
- Basic BinaryArray implementation
- FixedPostNumConn event and float implementations (#4)
- BinaryArray built-in functions
- CSR spmv gradient computation (#5)
- README and project documentation (#3, #6)

### Changed
- Upgraded project structure (#2)
- Updated FixedPostNumConn implementation (#4, #5)

---

## Version Comparison Links

- [0.4.1](https://github.com/chaobrain/brainevent/compare/v0.4.0...v0.4.1)
- [0.4.0](https://github.com/chaobrain/brainevent/compare/v0.3.0...v0.4.0)
- [0.3.0](https://github.com/chaobrain/brainevent/compare/v0.2.1...v0.3.0)
- [0.2.1](https://github.com/chaobrain/brainevent/compare/v0.2.0...v0.2.1)
- [0.2.0](https://github.com/chaobrain/brainevent/compare/v0.1.2...v0.2.0)
- [0.1.2](https://github.com/chaobrain/brainevent/compare/v0.1.1...v0.1.2)
- [0.1.1](https://github.com/chaobrain/brainevent/compare/v0.1.0...v0.1.1)
- [0.1.0](https://github.com/chaobrain/brainevent/compare/v0.0.7...v0.1.0)
- [0.0.7](https://github.com/chaobrain/brainevent/compare/v0.0.6...v0.0.7)
- [0.0.6](https://github.com/chaobrain/brainevent/compare/v0.0.5...v0.0.6)
- [0.0.5](https://github.com/chaobrain/brainevent/compare/V0.0.4...v0.0.5)
- [0.0.4](https://github.com/chaobrain/brainevent/compare/V0.1.0...V0.0.4)
- [V0.1.0 — GitHub tag, 2025-05-02, never published to PyPI](https://github.com/chaobrain/brainevent/releases/tag/V0.1.0)
