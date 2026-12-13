# Copyright 2025 BrainX Ecosystem Limited. All Rights Reserved.
# Licensed under the Apache License, Version 2.0:
# http://www.apache.org/licenses/LICENSE-2.0

import atexit
import ctypes
import enum
import functools
import importlib.util
import os
import re
import sys
import threading
import traceback
import warnings
from ctypes import c_void_p, c_int, c_int32, c_int64, c_uint32, c_size_t, c_char_p, POINTER, Structure, CFUNCTYPE
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Sequence, Tuple

import jax
import ml_dtypes
import numpy as np

from brainevent._op.ffi_naming import kernel_content_fingerprint
from brainevent._op.util import OutType, abstract_arguments
from brainevent._error import KernelRegistrationError

if TYPE_CHECKING:
    from brainevent._op._numba_callback_gate import _FfiCallbackGate

__all__ = [
    'numba_kernel',
]

numba_installed = importlib.util.find_spec('numba') is not None
_NUMBA_CPU_FFI_HANDLES: Dict[str, object] = {}
# Maps a kernel-identity/dtype signature to an already-registered FFI target name
# so repeated eager calls reuse one registration instead of leaking one per call
# (H1). Shapes are deliberately excluded from the key (F8): the callback
# re-derives shapes at run time from ``buf_ptr.dims``, so keying on them would
# mint (and immortalize) one target per distinct call shape.
_NUMBA_CPU_FFI_TARGETS: Dict[tuple, str] = {}
# Maps a registered target *name* to the content fingerprint of the kernel
# currently registered under it (or ``None`` for a counter-fallback name whose
# kernel could not be fingerprinted). Lets a fresh registration attempt for the
# same content reuse the name without re-registering with XLA (safe across
# module reloads), while a name collision between two *different* fingerprints
# (an astronomically unlikely sha256 collision) raises instead of silently
# rebinding the target to a different kernel (F14).
_NUMBA_CPU_FFI_NAME_FINGERPRINTS: Dict[str, Optional[str]] = {}
# Pins kernel objects that were memoized in ``_NUMBA_CPU_FFI_TARGETS`` via the
# fingerprint-reuse path.  Those kernels have no handler of their own (they
# share the first registration's handler), so without this pin the kernel
# could be garbage-collected and its ``id`` recycled by a *different* kernel,
# which would then wrongly hit the memo and dispatch to the old handler.
_NUMBA_CPU_FFI_KERNEL_PINS: Dict[int, object] = {}
_FFI_CALLBACK_COUNTER = 0
# Serializes target registration (trace/lowering time, distinct from execution).
_REGISTRATION_LOCK = threading.Lock()

# Whether :func:`_exit_guard` is registered with ``atexit``.
_EXIT_GUARD_REGISTERED = False
_EXIT_GUARD_LOCK = threading.Lock()
# Default wait, in seconds, for admitted callbacks at exit (BRAINEVENT_FFI_EXIT_TIMEOUT).
_EXIT_TIMEOUT = 30.0


class _GateList(list):
    """The native entry gates of Numba FFI targets, and whether exit closed them."""

    closed = False


# Each registered exit guard captures its own list, including across reloads.
_FFI_CALLBACK_GATES: _GateList = _GateList()


def _wait_for_inflight_executions() -> None:
    """Block on every live JAX array; run by ``atexit`` before interpreter finalization.

    A Numba FFI target is a ``ctypes`` trampoline into Python, so each call takes
    the GIL. An XLA worker that enters it after ``Py_FinalizeEx`` has begun blocks
    forever (Python 3.13 hangs threads that take the GIL during finalization), and
    the main thread then deadlocks joining XLA's worker pool when the client is
    collected. JAX guards its own host callbacks with runtime tokens awaited at
    exit; an FFI target that calls Python is invisible to that, so this handler
    waits for the executions instead: every in-flight execution has a live
    output array unless all its outputs were dropped. Errors of a failed
    computation are not this handler's to report and are swallowed.
    """
    try:
        arrays = jax.live_arrays()
    except Exception:  # noqa: BLE001 - never fail interpreter exit
        return
    for array in arrays:
        try:
            if not array.is_deleted():
                array.block_until_ready()
        except Exception:  # noqa: BLE001 - a failed computation is not ours to report here
            pass


def _exit_timeout() -> float:
    """Return the exit guard's wait for admitted callbacks, in seconds.

    ``BRAINEVENT_FFI_EXIT_TIMEOUT`` overrides the 30 s default; ``inf`` waits
    indefinitely and negative values do not wait.
    """
    try:
        return max(0.0, float(os.environ.get('BRAINEVENT_FFI_EXIT_TIMEOUT', _EXIT_TIMEOUT)))
    except ValueError:
        return _EXIT_TIMEOUT


def _exit_guard(_gates: _GateList = _FFI_CALLBACK_GATES) -> None:
    """Wait for live outputs, retain the client, then close native FFI entries.

    ``atexit`` runs handlers last-in first-out, and this guard is registered
    with the first Numba FFI target. An ``atexit`` handler registered *before*
    that runs after the guard: its Numba FFI executions fail with a "shutting
    down" error instead of entering Python. Admitted callbacks get
    ``BRAINEVENT_FFI_EXIT_TIMEOUT`` seconds (default 30) to return; after that
    a warning is issued and shutdown continues, so a callback that never
    returns cannot hang exit here (it may still block its own thread).
    """
    _wait_for_inflight_executions()
    if _CPU_HOLD_WANTED:
        _hold_cpu_client()  # the CPU client may have been replaced since the last registration
    with _EXIT_GUARD_LOCK:
        # A gate created from here on is born closed (see _guard_ffi_callback).
        _gates.closed = True
        gates = tuple(_gates)
    # Close outside the lock: an admitted callback may register a target.
    timeout = _exit_timeout()
    stuck = [gate for gate in gates if not gate.close(timeout)]
    if stuck:
        count = sum(gate.in_flight() for gate in stuck)
        warnings.warn(
            f'brainevent: {count} Numba FFI callback(s) still running {timeout:g} s after '
            f'interpreter exit began; continuing shutdown without them. Set '
            f'BRAINEVENT_FFI_EXIT_TIMEOUT to wait longer.',
            RuntimeWarning, stacklevel=2,
        )


# The CPU client held past interpreter finalization (:func:`_hold_cpu_client`), and
# whether a Numba CPU target was registered, so the exit guard refreshes the hold.
_HELD_CPU_CLIENT = None
_CPU_HOLD_WANTED = False


def _hold_cpu_client() -> None:
    """Hold one extra reference to the current CPU client, so finalization never destroys it.

    The wait of :func:`_wait_for_inflight_executions` cannot see an execution whose
    outputs were all dropped (#259): its worker may enter the trampoline after
    finalization began and hang there, and destroying the CPU client then joins
    that worker for good. The hold is a ``Py_IncRef`` that no Python container
    owns, so neither the clearing of module dicts nor the shutdown collection
    releases it: the client outlives finalization, a parked worker stays parked
    and the process exits. Trade-off: in a process that registered a Numba CPU
    target, the CPU client's destructor does not run at exit (the OS reclaims
    it). Only the CPU client: its workers run the CPU trampoline; the GPU client
    keeps its normal teardown. At most one client is held: after
    ``jax.clear_backends()`` the next call holds the new client and releases the
    old one, which returns it to the lifetime JAX gives it. Under
    ``jax_debug_leaked_clients_on_clear_backends`` nothing is held, as JAX would
    report the held client as leaked.
    """
    global _HELD_CPU_CLIENT, _CPU_HOLD_WANTED
    _CPU_HOLD_WANTED = True
    client = None
    if not getattr(jax.config, 'jax_debug_leaked_clients_on_clear_backends', False):
        try:
            client = jax.devices('cpu')[0].client
        except Exception:  # noqa: BLE001 - no CPU backend: no CPU worker can call the target
            pass
    with _EXIT_GUARD_LOCK:
        old = _HELD_CPU_CLIENT
        if client is old:
            return
        if client is not None:
            ctypes.pythonapi.Py_IncRef(ctypes.py_object(client))
        _HELD_CPU_CLIENT = client
        if old is not None:
            ctypes.pythonapi.Py_DecRef(ctypes.py_object(old))


def _register_exit_guard() -> None:
    """Register the exit guard and retain CPU callbacks and native gates.

    Called by every FFI handler whose target calls into Python (the Numba CPU and
    CUDA handlers), before the target is registered with XLA. ``atexit``
    handlers registered before this call run after the guard (see
    :func:`_exit_guard`).
    """
    global _EXIT_GUARD_REGISTERED
    with _EXIT_GUARD_LOCK:
        if not _EXIT_GUARD_REGISTERED:
            atexit.register(_exit_guard)
            # A queued target can outlive the interpreter itself. Its native
            # gate, error data and ctypes trampoline must all survive module
            # clearing. A raw tuple hold keeps both containers (and gates added
            # later) alive; the OS reclaims their memory on process exit.
            ctypes.pythonapi.Py_IncRef(ctypes.py_object((_NUMBA_CPU_FFI_HANDLES, _FFI_CALLBACK_GATES)))
            _EXIT_GUARD_REGISTERED = True


def _guard_ffi_callback(callback, native: Optional[tuple] = None) -> int:
    """Return a native entry that cannot call ctypes after the exit guard.

    Used by the Numba CPU and CUDA handlers alike: both targets are ctypes
    trampolines behind the same XLA FFI call frame. ``native`` is passed to
    :meth:`_FfiCallbackGate.wrap`.
    """
    from brainevent._op._numba_callback_gate import _FfiCallbackGate

    with _EXIT_GUARD_LOCK:
        if not _FFI_CALLBACK_GATES:
            gate = _FfiCallbackGate(
                frame_api_offset=XLA_FFI_CallFrame.api.offset,
                error_create_offset=XLA_FFI_Api.XLA_FFI_Error_Create.offset,
                error_args=XLA_FFI_Error_Create_Args(
                    struct_size=ctypes.sizeof(XLA_FFI_Error_Create_Args),
                    extension_start=None,
                    message=b'Numba FFI is shutting down',
                    errc=1,  # XLA_FFI_Error_Code_CANCELLED
                ),
            )
            if _FFI_CALLBACK_GATES.closed:
                gate.close(timeout=0)  # created after the exit guard: admit nothing
            _FFI_CALLBACK_GATES.append(gate)
        return _FFI_CALLBACK_GATES[0].wrap(callback, native=native)


def _detect_xla_ffi_api_version() -> Tuple[int, int]:
    """Return the ``(major, minor)`` XLA FFI API version the installed jaxlib implements.

    The metadata handshake (:meth:`NumbaCpuFfiHandler._ffi_callback`) must report
    an API version the running XLA framework accepts; XLA validates
    ``minimum <= reported <= framework``.  That framework version is
    jaxlib-specific — jaxlib 0.7/0.8 ship ``0.1``, 0.9 ships ``0.2``, and 0.10
    and 0.11 both ship ``0.3`` — so a value hardcoded to the newest release is
    rejected by
    every older jaxlib whose framework version is lower (the mismatch that broke
    the entire numba FFI path on ``jax < 0.10``).  Minor-version bumps are
    ABI-compatible (new struct fields are only appended and gated by
    ``struct_size``), so reporting the installed build's own version is always
    both accepted and safe.

    jaxlib bundles the authoritative numbers in ``xla/ffi/api/c_api.h``
    (``#define XLA_FFI_API_MAJOR`` / ``XLA_FFI_API_MINOR``); parse them so the
    reported version tracks whatever jaxlib is actually loaded.

    Returns
    -------
    tuple of int
        ``(major, minor)`` read from the installed jaxlib header, or ``(0, 1)``
        — the lowest version every jaxlib in the supported range accepts — when
        the header cannot be located or parsed.
    """
    try:
        import jaxlib
        header = os.path.join(
            os.path.dirname(jaxlib.__file__), 'include', 'xla', 'ffi', 'api', 'c_api.h'
        )
        major = minor = None
        with open(header, 'r') as fh:
            for line in fh:
                m = re.match(r'\s*#\s*define\s+XLA_FFI_API_MAJOR\s+(\d+)', line)
                if m:
                    major = int(m.group(1))
                    continue
                m = re.match(r'\s*#\s*define\s+XLA_FFI_API_MINOR\s+(\d+)', line)
                if m:
                    minor = int(m.group(1))
                if major is not None and minor is not None:
                    # Both defines found; no need to scan the rest of the header.
                    break
        if major is not None and minor is not None:
            return major, minor
    except Exception:
        pass
    # Universal floor: every jaxlib in the supported range (jax>=0.5) accepts 0.1.
    return 0, 1


# XLA FFI API version reported by this bridge during the metadata handshake.
# Detected from the installed jaxlib (see :func:`_detect_xla_ffi_api_version`)
# rather than hardcoded, so the bridge works across the supported jax range
# (0.7 → 0.11+) instead of only the newest release.
XLA_FFI_API_MAJOR, XLA_FFI_API_MINOR = _detect_xla_ffi_api_version()


# Highest ``(major, minor)`` jax release whose XLA FFI ABI — the
# ``XLA_FFI_API_MINOR`` value and the ``ffi.h`` struct layout mirrored by the
# ctypes definitions in this module — has been validated against this bridge.
# This replaces the former hard ``jax<0.11`` install pin: newer jax is allowed,
# but :func:`_warn_if_untested_jax` warns once if the ABI may have shifted.
_MAX_VALIDATED_JAX = (0, 12)

# Set the first time :func:`_warn_if_untested_jax` runs so the warning fires at
# most once per process.
_jax_ffi_compat_checked = False


def _warn_if_untested_jax() -> None:
    """Warn once if the installed jax is newer than the validated XLA FFI ABI.

    Called when the bridge actually uses the XLA FFI ABI (i.e. when an FFI
    target is registered with XLA). The numba FFI path mirrors the jaxlib
    ``ffi.h`` struct layout and the ``XLA_FFI_API_MINOR`` handshake by hand, so a
    jax/jaxlib release that changes that layout could silently break it. Rather
    than pin a hard upper bound at install time, the bridge runs against any jax
    and emits a single :class:`RuntimeWarning` when the installed version is
    newer than :data:`_MAX_VALIDATED_JAX`, pointing the user at the issue
    tracker. Parsing failures are ignored (no warning).
    """
    global _jax_ffi_compat_checked
    if _jax_ffi_compat_checked:
        return
    _jax_ffi_compat_checked = True
    try:
        version = tuple(int(part) for part in jax.__version__.split('.')[:2])
    except (AttributeError, ValueError):
        return
    if version > _MAX_VALIDATED_JAX:
        import warnings

        tested = f"{_MAX_VALIDATED_JAX[0]}.{_MAX_VALIDATED_JAX[1]}"
        warnings.warn(
            f"brainevent's numba XLA FFI bridge has been validated against "
            f"jax <= {tested}.x, but jax {jax.__version__} is installed. The XLA "
            f"FFI ABI (XLA_FFI_API_MINOR and the ffi.h struct layout) may have "
            f"changed; if numba kernels fail to compile or return wrong results, "
            f"please report it at "
            f"https://github.com/chaobrain/brainevent/issues.",
            RuntimeWarning,
            stacklevel=2,
        )


class XLA_FFI_Error_Code(enum.IntEnum):
    """Subset of XLA FFI error codes (mirrors ``absl::StatusCode``)."""
    OK = 0
    INVALID_ARGUMENT = 3
    UNIMPLEMENTED = 12
    INTERNAL = 13


# ---------------------------------------------------------------------------
# XLA FFI ctypes structure definitions
# (minimal set matching the XLA C header at jaxlib/include/xla/ffi/api/c_api.h
#  and warp._src.jax_experimental.xla_ffi)
# ---------------------------------------------------------------------------


class XLA_FFI_Extension_Type(enum.IntEnum):
    """XLA FFI extension type enumeration."""
    Metadata = 1


# Forward-declared for self-referencing pointer
class XLA_FFI_Extension_Base(Structure):
    """Base ctypes struct for XLA FFI extension chain nodes."""
    pass


XLA_FFI_Extension_Base._fields_ = [
    ("struct_size", c_size_t),
    ("type", c_int),  # XLA_FFI_Extension_Type
    ("next", POINTER(XLA_FFI_Extension_Base)),
]


class XLA_FFI_Api_Version(Structure):
    """ctypes struct for XLA FFI API version information."""
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("major_version", c_int),
        ("minor_version", c_int),
    ]


class XLA_FFI_Handler_TraitsBits(enum.IntEnum):
    """Bit flags for XLA FFI handler traits."""
    COMMAND_BUFFER_COMPATIBLE = 1 << 0


class XLA_FFI_TypeId(Structure):
    """ctypes struct for an XLA FFI type identifier (state type id)."""
    _fields_ = [
        ("type_id", c_int64),
    ]


class XLA_FFI_Metadata(Structure):
    """ctypes struct for XLA FFI handler metadata.

    Mirrors ``struct XLA_FFI_Metadata`` in jaxlib ``c_api.h``: the trailing
    ``state_type_id`` field must be present or XLA reads/writes past the end of
    the struct during the metadata handshake.
    """
    _fields_ = [
        ("struct_size", c_size_t),
        ("api_version", XLA_FFI_Api_Version),
        ("traits", c_uint32),
        ("state_type_id", XLA_FFI_TypeId),
    ]


class XLA_FFI_Metadata_Extension(Structure):
    """ctypes struct for XLA FFI metadata extension node."""
    _fields_ = [
        ("extension_base", XLA_FFI_Extension_Base),
        ("metadata", POINTER(XLA_FFI_Metadata)),
    ]


class XLA_FFI_Buffer(Structure):
    """ctypes struct for an XLA FFI buffer (tensor argument or return value)."""
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("dtype", c_int),  # XLA_FFI_DataType
        ("data", c_void_p),
        ("rank", c_int64),
        ("dims", POINTER(c_int64)),
    ]


class XLA_FFI_Args(Structure):
    """ctypes struct for XLA FFI call-frame input arguments."""
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("size", c_int64),
        ("types", POINTER(c_int)),  # XLA_FFI_ArgType*
        ("args", POINTER(c_void_p)),
    ]


class XLA_FFI_Rets(Structure):
    """ctypes struct for XLA FFI call-frame return values."""
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("size", c_int64),
        ("types", POINTER(c_int)),  # XLA_FFI_RetType*
        ("rets", POINTER(c_void_p)),
    ]


class XLA_FFI_Attrs(Structure):
    """ctypes struct for XLA FFI call-frame attributes."""
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("size", c_int64),
        ("types", POINTER(c_int)),  # XLA_FFI_AttrType*
        ("names", POINTER(c_void_p)),  # XLA_FFI_ByteSpan**
        ("attrs", POINTER(c_void_p)),
    ]


class XLA_FFI_CallFrame(Structure):
    """ctypes struct for an XLA FFI call frame passed to handler callbacks."""
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("api", c_void_p),  # const XLA_FFI_Api*
        ("ctx", c_void_p),  # XLA_FFI_ExecutionContext*
        ("stage", c_int),  # XLA_FFI_ExecutionStage
        ("args", XLA_FFI_Args),
        ("rets", XLA_FFI_Rets),
        ("attrs", XLA_FFI_Attrs),
        ("future", c_void_p),  # XLA_FFI_Future*
    ]


class XLA_FFI_Error_Create_Args(Structure):
    """ctypes struct for arguments to ``XLA_FFI_Error_Create``."""
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("message", c_char_p),
        ("errc", c_int),  # XLA_FFI_Error_Code
    ]


class XLA_FFI_Error_Destroy_Args(Structure):
    """ctypes struct for arguments to ``XLA_FFI_Error_Destroy``."""
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("error", c_void_p),  # XLA_FFI_Error*
    ]


class XLA_FFI_Stream_Get_Args(Structure):
    """ctypes struct for arguments to ``XLA_FFI_Stream_Get``."""
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("ctx", c_void_p),  # XLA_FFI_ExecutionContext*
        ("stream", c_void_p),  # void* (out)
    ]


class XLA_FFI_DeviceOrdinal_Get_Args(Structure):
    """ctypes struct for arguments to ``XLA_FFI_DeviceOrdinal_Get``.

    Mirrors ``struct XLA_FFI_DeviceOrdinal_Get_Args`` in jaxlib ``c_api.h``.
    ``device_ordinal`` is an out parameter: XLA writes the ordinal of the
    device this call executes on so the GPU bridge can bind the matching CUDA
    context before building device arrays (C3).
    """
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("ctx", c_void_p),  # XLA_FFI_ExecutionContext*
        ("device_ordinal", c_int32),  # int32_t (out)
    ]


# Function-pointer signatures for the API entries these bridges actually call.
XLA_FFI_Error_Create_Func = CFUNCTYPE(c_void_p, POINTER(XLA_FFI_Error_Create_Args))
XLA_FFI_Error_Destroy_Func = CFUNCTYPE(None, POINTER(XLA_FFI_Error_Destroy_Args))
XLA_FFI_Stream_Get_Func = CFUNCTYPE(c_void_p, POINTER(XLA_FFI_Stream_Get_Args))
XLA_FFI_DeviceOrdinal_Get_Func = CFUNCTYPE(c_void_p, POINTER(XLA_FFI_DeviceOrdinal_Get_Args))


class XLA_FFI_Api(Structure):
    """ctypes view of the XLA FFI API dispatch table (jaxlib ``c_api.h``).

    Every ``_XLA_FFI_API_STRUCT_FIELD`` entry is a function pointer, so the
    table can be modelled as a flat sequence of pointers.  The entries this
    bridge invokes (``XLA_FFI_Error_Create``, ``XLA_FFI_Error_Destroy`` and
    ``XLA_FFI_Stream_Get``) are typed as :class:`ctypes.CFUNCTYPE`; the rest are
    opaque ``c_void_p`` of the same width so the field offsets stay exact.
    """
    _fields_ = [
        ("struct_size", c_size_t),
        ("extension_start", POINTER(XLA_FFI_Extension_Base)),
        ("api_version", XLA_FFI_Api_Version),
        ("internal_api", c_void_p),
        ("XLA_FFI_Error_Create", XLA_FFI_Error_Create_Func),
        ("XLA_FFI_Error_GetMessage", c_void_p),
        ("XLA_FFI_Error_Destroy", XLA_FFI_Error_Destroy_Func),
        ("XLA_FFI_Handler_Register", c_void_p),
        ("XLA_FFI_Stream_Get", XLA_FFI_Stream_Get_Func),
        ("XLA_FFI_Type_Register", c_void_p),
        ("XLA_FFI_ExecutionContext_Get", c_void_p),
        ("XLA_FFI_State_Set", c_void_p),
        ("XLA_FFI_State_Get", c_void_p),
        ("XLA_FFI_DeviceMemory_Allocate", c_void_p),
        ("XLA_FFI_DeviceMemory_Free", c_void_p),
        ("XLA_FFI_ThreadPool_Schedule", c_void_p),
        ("XLA_FFI_ThreadPool_NumThreads", c_void_p),
        ("XLA_FFI_Future_Create", c_void_p),
        ("XLA_FFI_Future_SetAvailable", c_void_p),
        ("XLA_FFI_Future_SetError", c_void_p),
        ("XLA_FFI_RunId_Get", c_void_p),
        ("XLA_FFI_DeviceOrdinal_Get", XLA_FFI_DeviceOrdinal_Get_Func),
    ]


def make_ffi_error(api_ptr, code, message: str):
    """Build an ``XLA_FFI_Error*`` to return from a failed FFI callback.

    A typed FFI callback signals failure by returning a non-null
    ``XLA_FFI_Error*``.  Returning ``None`` (a null pointer) is XLA's *Ok*
    status, so an exception that is merely printed and swallowed is reported to
    XLA as success — producing silent wrong answers.  This constructs a real
    error object via the API table referenced by the call frame.

    Parameters
    ----------
    api_ptr : int or None
        Value of ``XLA_FFI_CallFrame.api`` (address of the ``XLA_FFI_Api``
        table).  ``None``/0 disables error creation.
    code : XLA_FFI_Error_Code or int
        Status code to attach to the error.
    message : str
        Human-readable message surfaced to the JAX caller.

    Returns
    -------
    int or None
        The ``XLA_FFI_Error*`` pointer value, or ``None`` when the API table is
        unavailable (in which case XLA falls back to Ok status).
    """
    if not api_ptr:
        return None
    api = ctypes.cast(api_ptr, POINTER(XLA_FFI_Api)).contents
    args = XLA_FFI_Error_Create_Args(
        struct_size=ctypes.sizeof(XLA_FFI_Error_Create_Args),
        extension_start=None,
        message=message.encode('utf-8'),
        errc=int(code),
    )
    return api.XLA_FFI_Error_Create(ctypes.byref(args))


def _destroy_xla_ffi_error(api, err_ptr) -> None:
    """Destroy an ``XLA_FFI_Error*`` obtained from a failed API call.

    XLA FFI error objects are heap-allocated by the framework and must be
    explicitly released via ``XLA_FFI_Error_Destroy``; leaving them undestroyed
    leaks one error object per failed lookup (F19).  Guards against a null
    ``XLA_FFI_Error_Destroy`` function pointer (older jaxlib may not populate
    every table entry) and swallows any failure while destroying — the
    original error being reported to the caller matters more than a clean
    teardown of this best-effort cleanup.

    Parameters
    ----------
    api : XLA_FFI_Api
        The dereferenced API dispatch table.
    err_ptr : int or None
        The ``XLA_FFI_Error*`` value to destroy; a falsy value is a no-op.
    """
    if not err_ptr:
        return
    destroy_fn = api.XLA_FFI_Error_Destroy
    if not destroy_fn:
        return
    try:
        args = XLA_FFI_Error_Destroy_Args(
            struct_size=ctypes.sizeof(XLA_FFI_Error_Destroy_Args),
            extension_start=None,
            error=err_ptr,
        )
        destroy_fn(ctypes.byref(args))
    except Exception:  # noqa: BLE001 - best-effort cleanup only
        pass


def get_xla_stream(api_ptr, ctx) -> int:
    """Return the CUDA stream XLA assigned to this FFI call.

    A GPU FFI handler must launch its kernel on the stream XLA hands it, not on
    a stream of its own; otherwise the kernel races XLA's own work on the device
    (use-before-write / write-after-read hazards).  ``XLA_FFI_Stream_Get``
    returns an ``XLA_FFI_Error*`` whose non-null value previously went unchecked
    — a failed lookup would silently yield a null/garbage stream.

    Parameters
    ----------
    api_ptr : int
        Value of ``XLA_FFI_CallFrame.api`` (address of the ``XLA_FFI_Api``).
    ctx : int
        Value of ``XLA_FFI_CallFrame.ctx`` (the execution context).

    Returns
    -------
    int
        The CUDA stream handle as an integer (``0`` is the legal default
        stream).

    Raises
    ------
    RuntimeError
        If the API table is unavailable or ``XLA_FFI_Stream_Get`` reports an
        error.  Raised (not swallowed) so the surrounding callback converts it
        into a real ``XLA_FFI_Error`` rather than returning a wrong answer.
    """
    if not api_ptr:
        raise RuntimeError('XLA FFI API table pointer is null; cannot resolve the CUDA stream.')
    api = ctypes.cast(api_ptr, POINTER(XLA_FFI_Api)).contents
    args = XLA_FFI_Stream_Get_Args(
        struct_size=ctypes.sizeof(XLA_FFI_Stream_Get_Args),
        extension_start=None,
        ctx=ctx,
        stream=None,
    )
    err = api.XLA_FFI_Stream_Get(ctypes.byref(args))
    if err:
        _destroy_xla_ffi_error(api, err)
        raise RuntimeError('XLA_FFI_Stream_Get reported an error while resolving the CUDA stream.')
    # ``stream`` may legitimately be 0 (the default stream); only a hard lookup
    # failure (signalled by *err*) is an error.  Normalise None -> 0.
    return int(args.stream) if args.stream else 0


def get_device_ordinal(api_ptr, ctx):
    """Return the device ordinal XLA placed this FFI call on, or ``None``.

    Used by the GPU bridge to bind the matching CUDA context
    (``with cuda.gpus[ordinal]:``) before constructing device arrays, so a
    multi-GPU execution builds arrays and launches on the device that actually
    owns the buffers (C3).  Returns ``None`` when the ordinal cannot be queried
    (older jaxlib that does not populate ``XLA_FFI_DeviceOrdinal_Get``), letting
    the caller fall back to numba's current device.

    Parameters
    ----------
    api_ptr : int
        Value of ``XLA_FFI_CallFrame.api``.
    ctx : int
        Value of ``XLA_FFI_CallFrame.ctx``.

    Returns
    -------
    int or None
        The device ordinal, or ``None`` if it is unavailable.
    """
    if not api_ptr:
        return None
    try:
        api = ctypes.cast(api_ptr, POINTER(XLA_FFI_Api)).contents
        fn = api.XLA_FFI_DeviceOrdinal_Get
        if not fn:
            return None
        args = XLA_FFI_DeviceOrdinal_Get_Args(
            struct_size=ctypes.sizeof(XLA_FFI_DeviceOrdinal_Get_Args),
            extension_start=None,
            ctx=ctx,
            device_ordinal=-1,
        )
        err = fn(ctypes.byref(args))
        if err or args.device_ordinal < 0:
            _destroy_xla_ffi_error(api, err)
            return None
        return int(args.device_ordinal)
    except Exception:  # noqa: BLE001 - ordinal is best-effort; fall back to current device
        return None


# XLA FFI dtype enum -> numpy dtype mapping
# (from xla/ffi/api/c_api.h XLA_FFI_DataType)
_XLA_FFI_DTYPE_TO_NUMPY = {
    1: np.dtype(np.bool_),  # PRED
    2: np.dtype(np.int8),  # S8
    3: np.dtype(np.int16),  # S16
    4: np.dtype(np.int32),  # S32
    5: np.dtype(np.int64),  # S64
    6: np.dtype(np.uint8),  # U8
    7: np.dtype(np.uint16),  # U16
    8: np.dtype(np.uint32),  # U32
    9: np.dtype(np.uint64),  # U64
    10: np.dtype(np.float16),  # F16
    11: np.dtype(np.float32),  # F32
    12: np.dtype(np.float64),  # F64
    15: np.dtype(np.complex64),  # C64
    16: np.dtype(ml_dtypes.bfloat16),  # BF16
    18: np.dtype(np.complex128),  # C128
}

# XLA FFI dtype codes that are known to the ``XLA_FFI_DataType`` enum but this
# bridge deliberately refuses to interpret, mapped to a human-readable reason
# (L18).  Two families are explicitly called out rather than left to the
# generic "unknown code" branch, because a wrong guess here is dangerous in a
# specific way:
#
# - Packed sub-byte integer/float types (S1/U1, S2/U2, S4/U4, F4E2M1FN) pack
#   more than one logical element per byte.  ``ml_dtypes``/numpy report
#   ``itemsize == 1`` for these (or cannot represent them at all), so a byte
#   count computed as ``size * dtype.itemsize`` in :func:`_numpy_from_buffer`
#   would be silently wrong (typically too large), producing an
#   out-of-bounds read past the end of the real buffer.
# - FP8 codes are byte-exact (1 byte/element) so an incorrect mapping would
#   not read out of bounds, but would silently reinterpret the bits under the
#   wrong float format.  Rejecting them is safer than an accidental
#   byte-exact "success" that returns numerically wrong results.
#
# (from xla/ffi/api/c_api.h XLA_FFI_DataType)
_XLA_FFI_DTYPE_REJECTED = {
    30: 'S1: packed sub-byte signed 1-bit integer',
    26: 'S2: packed sub-byte signed 2-bit integer',
    21: 'S4: packed sub-byte signed 4-bit integer',
    31: 'U1: packed sub-byte unsigned 1-bit integer',
    27: 'U2: packed sub-byte unsigned 2-bit integer',
    22: 'U4: packed sub-byte unsigned 4-bit integer',
    32: 'F4E2M1FN: packed sub-byte 4-bit float',
    19: 'F8E5M2: 8-bit float',
    29: 'F8E3M4: 8-bit float',
    28: 'F8E4M3: 8-bit float',
    20: 'F8E4M3FN: 8-bit float',
    23: 'F8E4M3B11FNUZ: 8-bit float',
    24: 'F8E5M2FNUZ: 8-bit float',
    25: 'F8E4M3FNUZ: 8-bit float',
    33: 'F8E8M0FNU: 8-bit float (exponent-only)',
}


def resolve_buffer_dtype(dtype_code: int, fallback: np.dtype) -> np.dtype:
    """Resolve an XLA FFI dtype enum to a numpy dtype.

    Every code not present in the supported-dtype table now raises — a code
    absent from the table has no guaranteed byte layout in this bridge, and
    silently substituting the trace-time *fallback* dtype risks
    misinterpreting the buffer's bytes (L18).  This is most dangerous for
    packed sub-byte types (``int4``/``int2``/``int1``/``F4E2M1FN``): numpy
    reports their itemsize as a full byte, so a fallback would compute too
    large a byte count in :func:`_numpy_from_buffer` and read past the end of
    the real buffer.  Codes known to correspond to a packed sub-byte or FP8
    format are rejected with an explicit, named reason; any other unmapped
    code is rejected with a generic "unrecognized" message.

    Parameters
    ----------
    dtype_code : int
        ``XLA_FFI_Buffer.dtype`` value (an ``XLA_FFI_DataType`` enum).
    fallback : numpy.dtype
        The trace-time (abstract) dtype JAX assigned to the buffer.  No longer
        used to resolve the dtype; retained only to name it in the raised
        error message for debugging context.

    Returns
    -------
    numpy.dtype
        The resolved element dtype.

    Raises
    ------
    ValueError
        If *dtype_code* is a packed sub-byte or FP8 code this bridge refuses
        to interpret, or is not recognized at all.

    Examples
    --------
    .. code-block:: python

        >>> import numpy as np
        >>> resolve_buffer_dtype(11, np.dtype(np.float32))  # F32
        dtype('float32')

        >>> resolve_buffer_dtype(21, np.dtype(np.float32))  # S4 (packed)
        Traceback (most recent call last):
            ...
        ValueError: XLA FFI buffer dtype code 21 (S4: packed sub-byte signed 4-bit integer) is not supported by the numba FFI bridge...
    """
    if dtype_code in _XLA_FFI_DTYPE_TO_NUMPY:
        return _XLA_FFI_DTYPE_TO_NUMPY[dtype_code]
    reason = _XLA_FFI_DTYPE_REJECTED.get(dtype_code)
    if reason is not None:
        raise ValueError(
            f'XLA FFI buffer dtype code {dtype_code} ({reason}) is not supported by the '
            f'numba FFI bridge (trace-time dtype was {np.dtype(fallback)}). Packed sub-byte '
            f'and FP8 formats have no safe byte-layout mapping to a numpy dtype here; '
            f'reinterpreting the bytes under a fallback dtype could read out of bounds or '
            f'silently return wrong values.'
        )
    raise ValueError(
        f'Unrecognized XLA FFI buffer dtype code {dtype_code} (trace-time dtype was '
        f'{np.dtype(fallback)}). The numba FFI bridge has no mapping for this code and '
        f'refuses to guess its byte layout by falling back to the trace-time dtype; please '
        f'file an issue at https://github.com/chaobrain/brainevent/issues if this dtype '
        f'should be supported.'
    )


def _numpy_from_buffer(data_ptr, shape, dtype):
    """Create a numpy array viewing a raw XLA buffer pointer.

    Reconstructs the array from a raw-byte view (``np.frombuffer`` over a
    ``ctypes`` char array) rather than ``numpy.ctypeslib.as_ctypes_type``, which
    raises for ``float16``, ``bfloat16``, ``complex64`` and ``complex128``.  The
    byte view is exact for every fixed-width dtype and remains writable, so a
    numba kernel can write results straight into the output buffer.

    Parameters
    ----------
    data_ptr : int
        Address of the buffer's first byte.
    shape : tuple of int
        Logical shape of the array.
    dtype : numpy.dtype
        Element type used to interpret the raw bytes.

    Returns
    -------
    numpy.ndarray
        Array of *shape* and *dtype* sharing memory with the buffer, or a fresh
        empty array when the buffer holds zero elements.
    """
    dtype = np.dtype(dtype)
    size = 1
    for dim in shape:
        size *= int(dim)
    if size == 0:
        return np.empty(shape, dtype=dtype)
    nbytes = size * dtype.itemsize
    raw = (ctypes.c_char * nbytes).from_address(data_ptr)
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def _report_unreportable_ffi_error(name: str, exc: BaseException) -> None:
    """Loudly warn that a kernel exception could not be reported to XLA.

    :func:`make_ffi_error` returns ``None`` when the call frame's API table
    pointer is unavailable — but ``None`` is exactly what a *successful*
    typed FFI callback returns. In that (should-be-unreachable-in-practice)
    case, an exception would otherwise be silently swallowed and XLA would
    treat the call as Ok, handing the caller uninitialized or stale output
    with no error raised at all (F19). Since the normal error-reporting path
    is unavailable, this writes directly to file descriptor 2 rather than
    relying on Python-level ``sys.stderr`` (which may itself be redirected or
    broken in whatever unusual state got us here).

    Parameters
    ----------
    name : str
        The FFI target name of the kernel that raised.
    exc : BaseException
        The exception the kernel callback caught.
    """
    message = (
        f"\n{'!' * 78}\n"
        f"brainevent FATAL: numba CPU FFI kernel {name!r} raised "
        f"{type(exc).__name__}: {exc}, but the XLA FFI API table pointer was "
        f"unavailable, so this error could NOT be reported to XLA. XLA will "
        f"treat this call as successful (Ok status) and the caller may "
        f"receive uninitialized or stale output with NO error raised.\n"
        f"{'!' * 78}\n"
    )
    try:
        os.write(2, message.encode('utf-8', errors='replace'))
    except Exception:  # noqa: BLE001 - fd 2 itself is unavailable; last resort
        try:
            print(message, file=sys.stderr)
        except Exception:  # noqa: BLE001 - nothing else can be done
            pass


# The typed FFI callback signature: void* fn(XLA_FFI_CallFrame*)
_FFI_CALLBACK_TYPE = CFUNCTYPE(c_void_p, POINTER(XLA_FFI_CallFrame))


class NumbaCpuFfiHandler:
    """Typed FFI handler that bridges XLA's typed FFI protocol to a numba kernel.

    Notes
    -----
    Input/output *shapes* are intentionally not stored: the callback derives
    the runtime shape of every buffer from ``XLA_FFI_Buffer.dims`` on each
    call, so a per-registration shape would be dead weight and, worse, would
    encourage keying registrations on shape (which leaks one target per
    distinct call shape — audit finding 8). ``input_dtypes``/``output_dtypes``
    *are* still stored: they are folded into error messages raised by
    :func:`resolve_buffer_dtype` for debugging context.

    The instance self-pins into the module-level :data:`_NUMBA_CPU_FFI_HANDLES`
    registry as the last step of construction (audit finding 7): XLA's target
    registry is process-global and permanent once ``register_ffi_target``
    returns, but nothing about that registration keeps this handler (and its
    ctypes trampoline) alive on its own. Without the self-pin, a directly
    constructed handler that goes out of scope leaves XLA holding a dangling
    function pointer — a later ``ffi_call`` to *name* is a use-after-free, not
    a catchable Python error. The exit guard retains the registry past module
    clearing so these callbacks and their native entry gates outlive the held
    CPU client during shutdown. The gates prevent late calls from entering
    ctypes after Python has destroyed its interpreter state.
    """

    def __init__(
        self,
        name: str,
        kernel,
        input_dtypes: Tuple[np.dtype, ...],
        output_dtypes: Tuple[np.dtype, ...],
    ):
        self.name = name
        self.kernel = kernel
        self.input_dtypes = input_dtypes
        self.output_dtypes = output_dtypes

        # Create the ctypes callback - must be stored as an attribute to prevent GC
        self._callback = _FFI_CALLBACK_TYPE(self._ffi_callback)
        # The compiled entry (#228): None until it is compiled, False if this
        # target has none. The first successful call publishes it to the slot,
        # whose entry the gate tries before the Python callback; both must
        # live as long as XLA.
        self._native: Any = None  # a numba cfunc once compiled
        self._native_slot = ctypes.c_uint64(0)
        self._native_error = XLA_FFI_Error_Create_Args(
            struct_size=ctypes.sizeof(XLA_FFI_Error_Create_Args),
            extension_start=None,
            message=f'Numba CPU kernel {name!r} raised; numba printed the exception to stderr'.encode(),
            errc=int(XLA_FFI_Error_Code.INTERNAL),
        )
        # The target calls into Python: wait for in-flight executions at exit,
        # and keep the CPU client out of finalization (#259).
        _register_exit_guard()
        _hold_cpu_client()
        self._callback_address = _guard_ffi_callback(
            self._callback, native=(self._native_slot, self._native_error)
        )

        # Register as an FFI target (typed FFI api_version=1 is the default in JAX 0.9+)
        _warn_if_untested_jax()
        capsule = jax.ffi.pycapsule(self._callback_address)
        jax.ffi.register_ffi_target(name, capsule, platform="cpu")

        # Self-pin (F7): from this point XLA holds a raw function pointer into
        # ``self._callback``; nothing may allow ``self`` to be collected while
        # that registration is live. Pinning here — rather than relying solely
        # on the module-level factory below — makes registration and lifetime
        # inseparable even for direct construction (as the test suite itself
        # does). Re-pinning the same name to the same handler is idempotent.
        _NUMBA_CPU_FFI_HANDLES[name] = self

    def _ffi_callback(self, call_frame_ptr):
        """Typed FFI callback matching XLA_FFI_Handler signature."""
        try:
            call_frame = call_frame_ptr.contents

            # Check for a metadata query extension. XLA chains extension nodes
            # via ``.next``; a future jaxlib that prepends another extension
            # ahead of Metadata would break a handshake that only inspected
            # ``extension_start`` itself (F19), so walk the whole chain.
            ext_ptr = call_frame.extension_start
            while ext_ptr:
                ext = ext_ptr.contents
                if ext.type == int(XLA_FFI_Extension_Type.Metadata):
                    metadata_ext = ctypes.cast(
                        ext_ptr, POINTER(XLA_FFI_Metadata_Extension)
                    ).contents
                    metadata = metadata_ext.metadata.contents
                    metadata.api_version.major_version = XLA_FFI_API_MAJOR
                    metadata.api_version.minor_version = XLA_FFI_API_MINOR
                    metadata.traits = 0  # not command-buffer-compatible
                    return None  # success
                ext_ptr = ext.next

            # Extract input buffers
            n_inputs = call_frame.args.size
            input_arrays, input_specs = [], []
            for i in range(n_inputs):
                buf_ptr = ctypes.cast(
                    call_frame.args.args[i], POINTER(XLA_FFI_Buffer)
                ).contents
                shape = tuple(buf_ptr.dims[d] for d in range(buf_ptr.rank))
                dtype = resolve_buffer_dtype(buf_ptr.dtype, self.input_dtypes[i])
                input_arrays.append(_numpy_from_buffer(buf_ptr.data, shape, dtype))
                input_specs.append((buf_ptr.dtype, buf_ptr.rank))

            # Extract output buffers
            n_outputs = call_frame.rets.size
            output_arrays, output_specs = [], []
            for i in range(n_outputs):
                buf_ptr = ctypes.cast(
                    call_frame.rets.rets[i], POINTER(XLA_FFI_Buffer)
                ).contents
                shape = tuple(buf_ptr.dims[d] for d in range(buf_ptr.rank))
                dtype = resolve_buffer_dtype(buf_ptr.dtype, self.output_dtypes[i])
                output_arrays.append(_numpy_from_buffer(buf_ptr.data, shape, dtype))
                output_specs.append((buf_ptr.dtype, buf_ptr.rank))

            # Call the numba kernel.  No global lock is held: every call works
            # only on its own call-local input/output arrays, so concurrent XLA
            # worker threads cannot race here (H7).
            self.kernel(*input_arrays, *output_arrays)
            if self._native is None:  # nothing compiled it on the calling thread
                self._build_native(tuple(input_specs), tuple(output_specs))
            if self._native and not self._native_slot.value:
                self._native_slot.value = self._native.address

        except Exception as exc:  # noqa: BLE001 - surfaced to XLA as an FFI error
            traceback.print_exc()
            try:
                api_ptr = call_frame_ptr.contents.api
            except Exception:
                api_ptr = None
            if not api_ptr:
                # make_ffi_error(None, ...) returns None below -- XLA's Ok
                # status. This branch should be unreachable in practice (XLA
                # always populates the call frame's API pointer), but if it
                # ever happens, fail loudly instead of silently.
                _report_unreportable_ffi_error(self.name, exc)
            return make_ffi_error(
                api_ptr,
                XLA_FFI_Error_Code.INTERNAL,
                f'Numba CPU kernel {self.name!r} raised '
                f'{type(exc).__name__}: {exc}',
            )

        return None  # success

    def _compile(self, input_specs, output_specs) -> None:
        """Compile the kernel and its entry for these buffers on this thread.

        Parameters
        ----------
        input_specs, output_specs : tuple of (numpy.dtype, int)
            The dtype and rank of each buffer.

        Notes
        -----
        :func:`numba_kernel` calls this where the ``ffi_call`` is traced, so
        that the first call does not run the numba compiler on an XLA thread
        (#280): numba's type inference enters ``warnings.catch_warnings``,
        whose state is process-wide, and its exit there undoes a
        ``catch_warnings`` the caller opened meanwhile. Buffers of another
        dtype or rank at run time (a batched ``vmap_method``) still compile on
        their first call.
        """
        import numba

        try:
            self.kernel.compile(tuple(
                numba.typeof(np.empty((0,) * rank, dtype)) for dtype, rank in input_specs + output_specs
            ))
        except Exception:  # noqa: BLE001 - e.g. compiling disabled; a typing error raises on the first call
            pass
        if self._native is None:
            code = {dtype: code for code, dtype in _XLA_FFI_DTYPE_TO_NUMPY.items()}
            self._build_native(
                tuple((code.get(dtype), rank) for dtype, rank in input_specs),
                tuple((code.get(dtype), rank) for dtype, rank in output_specs),
            )

    def _build_native(self, input_specs, output_specs) -> None:
        """Compile the entry for one call's buffers.

        Parameters
        ----------
        input_specs, output_specs : tuple of (int, int)
            The XLA dtype code and rank of each buffer.

        Notes
        -----
        Runs once per handler. A kernel the entry cannot call stays on the
        Python path: parallel kernels, because the GIL is what keeps their
        launches from overlapping (the workqueue threading layer aborts on
        concurrent launches), and buffers of dtypes numba cannot view.
        """
        # shortcut: one entry per target, for the dtypes and ranks of its first
        # traced call (or, for a target nothing traced, its first call); other
        # calls of the target take the Python path. Build one entry per
        # signature if a target is called with mixed signatures in hot loops.
        self._native = False
        options = getattr(self.kernel, 'targetoptions', None)
        if (
            options is None
            or options.get('parallel')
            or ctypes.sizeof(c_void_p) != 8
            or any(code not in _NATIVE_DTYPE_CODES for code, _ in input_specs + output_specs)
        ):
            return
        try:
            entry = _compile_native_entry(self.kernel, input_specs, output_specs)
        except Exception:  # noqa: BLE001 - the Python path stays correct
            return
        self._native = entry  # keeps the compiled code alive


# XLA dtype codes the compiled entry views; numba has no float16/bfloat16 arrays.
_NATIVE_DTYPE_CODES = frozenset(_XLA_FFI_DTYPE_TO_NUMPY) - {10, 16}


def _compile_native_entry(kernel, input_specs, output_specs):
    """Compile ``int64 entry(int64 frame)``, which calls *kernel* without Python.

    The entry returns 1 before touching any buffer unless the frame has
    exactly the given buffers (XLA dtype code and rank each) and no metadata
    query; then it calls *kernel* on views of the buffers and returns 2. A
    numba cfunc returns 0 when the kernel raised.
    """
    import numba

    _pointer, _word, _int = _native_helpers()
    args = XLA_FFI_CallFrame.args.offset
    rets = XLA_FFI_CallFrame.rets.offset
    lines = [
        'def entry(frame):',
        f'    ext = _word(frame + {XLA_FFI_CallFrame.extension_start.offset})',
        '    while ext != 0:',
        f'        if _int(ext + {XLA_FFI_Extension_Base.type.offset}) == {int(XLA_FFI_Extension_Type.Metadata)}:',
        '            return 1',
        f'        ext = _word(ext + {XLA_FFI_Extension_Base.next.offset})',
        f'    if _word(frame + {args + XLA_FFI_Args.size.offset}) != {len(input_specs)}:',
        '        return 1',
        f'    if _word(frame + {rets + XLA_FFI_Rets.size.offset}) != {len(output_specs)}:',
        '        return 1',
        f'    args = _word(frame + {args + XLA_FFI_Args.args.offset})',
        f'    rets = _word(frame + {rets + XLA_FFI_Rets.rets.offset})',
    ]
    buffers = [('args', i) for i in range(len(input_specs))] + [('rets', i) for i in range(len(output_specs))]
    views = []
    for n, ((table, i), (code, rank)) in enumerate(zip(buffers, input_specs + output_specs)):
        lines += [
            f'    b{n} = _word({table} + {8 * i})',
            f'    if _int(b{n} + {XLA_FFI_Buffer.dtype.offset}) != {code}:',
            '        return 1',
            f'    if _word(b{n} + {XLA_FFI_Buffer.rank.offset}) != {rank}:',
            '        return 1',
        ]
        dims = ''.join(f'_word(d{n} + {8 * d}), ' for d in range(rank))
        data = f'_pointer(_word(b{n} + {XLA_FFI_Buffer.data.offset}))'
        views += [
            f'    d{n} = _word(b{n} + {XLA_FFI_Buffer.dims.offset})',
            # A rank-0 buffer is viewed as one element, then as a 0-d array.
            f'    x{n} = numba.carray({data}, ({dims or "1,"}), D{code})' + ('' if rank else '.reshape(())'),
        ]
    lines += views + [f'    kernel({", ".join(f"x{n}" for n in range(len(buffers)))})', '    return 2']
    namespace = {
        'numba': numba, '_pointer': _pointer, '_word': _word, '_int': _int, 'kernel': kernel,
        **{f'D{code}': _XLA_FFI_DTYPE_TO_NUMPY[code] for code in _NATIVE_DTYPE_CODES},
    }
    exec('\n'.join(lines), namespace)
    return numba.cfunc(numba.types.int64(numba.types.int64))(namespace['entry'])


@functools.lru_cache(maxsize=None)
def _native_helpers():
    """Numba helpers that view an address as a pointer, an int64 or an int32."""
    import numba
    from numba import types
    from numba.extending import intrinsic

    @intrinsic
    def _pointer(typingctx, address):
        def codegen(context, builder, signature, args):
            return builder.inttoptr(args[0], context.get_value_type(types.voidptr))

        return types.voidptr(types.int64), codegen

    @numba.njit
    def _word(address):
        return numba.carray(_pointer(address), (1,), np.int64)[0]

    @numba.njit
    def _int(address):
        return numba.carray(_pointer(address), (1,), np.int32)[0]

    return _pointer, _word, _int


def _ensure_sequence(outs: OutType):
    if isinstance(outs, Sequence):
        return tuple(outs)
    return (outs,)


def _normalize_shapes_and_dtypes(
    shapes: Sequence[Sequence[int]],
    dtypes: Sequence[object],
    kind: str,
) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[np.dtype, ...]]:
    if len(shapes) != len(dtypes):
        raise ValueError(f'Number of {kind} shapes ({len(shapes)}) must match number of dtypes ({len(dtypes)}).')
    normalized_shapes = tuple(tuple(int(dim) for dim in shape) for shape in shapes)
    normalized_dtypes = tuple(np.dtype(dtype) for dtype in dtypes)
    return normalized_shapes, normalized_dtypes


def _numba_target_options(kernel) -> tuple:
    """Return the dispatcher's compile options (``parallel``, ``fastmath``, ...).

    They are not part of the Python function, so the content fingerprint must
    include them: otherwise a ``parallel=True`` kernel reuses the target of a
    byte-identical serial one.
    """
    options = getattr(kernel, 'targetoptions', None) or {}
    return tuple(
        (key, frozenset(value) if isinstance(value, set) else value)
        for key, value in sorted(options.items())
    )


def _register_numba_cpu_ffi_target(
    kernel,
    input_shapes: Tuple[Tuple[int, ...], ...],
    input_dtypes: Tuple[np.dtype, ...],
    output_shapes: Tuple[Tuple[int, ...], ...],
    output_dtypes: Tuple[np.dtype, ...],
):
    """Register (or reuse) the FFI target for *kernel*, returning its name and output types.

    Two independent caches are layered here:

    1. A fast in-process memo keyed on ``(id(kernel), input_dtypes,
       output_dtypes)`` (F8 — shapes are deliberately excluded: the callback
       re-derives shapes at run time from ``buf_ptr.dims``, so keying on them
       would mint one target per distinct call shape and leak entries
       forever). This is the hot path for repeated eager calls.
    2. A content-derived name (F14): ``brainevent_numba_ffi_{fingerprint}``
       where *fingerprint* is :func:`kernel_content_fingerprint`. Two
       textually identical kernels — including a freshly redefined function
       after a module reload — produce the same name and reuse the existing
       registration *without* re-registering with XLA. A name collision
       between two *different* fingerprints (a sha256 collision, astronomically
       unlikely) raises :class:`KernelRegistrationError` rather than silently
       rebinding the target to a different kernel. When the kernel closes over
       a value with no deterministic byte representation,
       :func:`kernel_content_fingerprint` returns ``None`` and this falls back
       to the previous per-process counter scheme for that kernel only —
       correctness is unaffected, only cross-process/name stability is lost.
    """
    global _FFI_CALLBACK_COUNTER

    if not numba_installed:
        raise ImportError('Numba is required to compile the CPU kernel for the custom operator.')

    out_types = tuple(
        jax.ShapeDtypeStruct(shape, dtype)
        for shape, dtype in zip(output_shapes, output_dtypes)
    )

    # Reuse an existing registration for an identical kernel/signature.  Every
    # eager call would otherwise mint a fresh target name and register a new FFI
    # handler, leaking one handler (and ctypes callback) per call (H1).  The
    # cached handler keeps *kernel* alive, so ``id(kernel)`` cannot be recycled
    # while the entry lives.
    signature = (id(kernel), input_dtypes, output_dtypes)
    with _REGISTRATION_LOCK:
        cached_name = _NUMBA_CPU_FFI_TARGETS.get(signature)
        if cached_name is not None:
            return cached_name, out_types

        fingerprint = kernel_content_fingerprint(kernel, extra=_numba_target_options(kernel))
        if fingerprint is not None:
            target_name = f'brainevent_numba_ffi_{fingerprint}'
            existing_fingerprint = _NUMBA_CPU_FFI_NAME_FINGERPRINTS.get(target_name)
            if existing_fingerprint is not None:
                if existing_fingerprint == fingerprint:
                    # Same content already registered under this name (e.g. a
                    # module reload re-ran this call site with a freshly
                    # defined but byte-identical kernel) -- reuse without
                    # touching XLA's registry again.  Pin *this* kernel object:
                    # the shared handler keeps only the FIRST kernel alive, and
                    # the memo entry below is keyed on this kernel's ``id``.
                    _NUMBA_CPU_FFI_KERNEL_PINS[id(kernel)] = kernel
                    _NUMBA_CPU_FFI_TARGETS[signature] = target_name
                    return target_name, out_types
                raise KernelRegistrationError(
                    f'FFI target name {target_name!r} is already registered for a kernel '
                    f'with a different content fingerprint ({existing_fingerprint!r} != '
                    f'{fingerprint!r}). This is a sha256 collision between two distinct '
                    f'kernel contents and should be astronomically unlikely; if it happens, '
                    f'please report it at https://github.com/chaobrain/brainevent/issues.'
                )
        else:
            # Unserializable closure/global (e.g. a captured object with no
            # deterministic byte representation): fall back to a per-process
            # unique counter name for this kernel only. This loses
            # cross-process name stability (jax.export of this specific
            # kernel is not portable) but never correctness.
            target_name = f'brainevent_numba_ffi_{_FFI_CALLBACK_COUNTER}'
            _FFI_CALLBACK_COUNTER += 1

        handler = NumbaCpuFfiHandler(
            name=target_name,
            kernel=kernel,
            input_dtypes=input_dtypes,
            output_dtypes=output_dtypes,
        )
        # NumbaCpuFfiHandler.__init__ already self-pins into
        # _NUMBA_CPU_FFI_HANDLES (F7); nothing further to do here for lifetime.
        _NUMBA_CPU_FFI_NAME_FINGERPRINTS[target_name] = fingerprint
        _NUMBA_CPU_FFI_TARGETS[signature] = target_name

    return target_name, out_types


def numba_kernel(
    kernel: Callable,
    outs: OutType,
    *,
    vmap_method: str | None = None,
    input_output_aliases: dict[int, int] | None = None,
) -> Callable:
    """Create a JAX-callable function from a Numba CPU kernel.

    Wraps a Numba JIT-compiled CPU kernel (decorated with ``@numba.njit``)
    so it can be called from JAX on CPU.  The kernel operates on memory
    directly through the XLA FFI (Foreign Function Interface).

    Parameters
    ----------
    kernel : callable
        A Numba CPU kernel function decorated with ``@numba.njit``.
    outs : jax.ShapeDtypeStruct or sequence of jax.ShapeDtypeStruct
        Output specification.  A single struct for one output, or a
        sequence for multiple outputs.
    vmap_method : str or None, optional
        The method to use for vmapping this kernel.  See JAX documentation
        for ``jax.ffi.ffi_call``.  Default is ``None``.
    input_output_aliases : dict of int to int or None, optional
        Mapping from input indices to output indices for in-place
        operations.  Default is ``None``.

    Returns
    -------
    callable
        A function that takes JAX arrays as inputs and returns JAX
        arrays as outputs.  Compatible with ``jax.jit`` and other
        transformations.

    Raises
    ------
    ImportError
        If Numba is not installed.
    TypeError
        If *kernel* is not a Numba CPU dispatcher.

    Notes
    -----
    The Numba kernel function should:

    - Accept input arrays followed by output arrays as arguments.
    - Write results directly to the output arrays.
    - Not return any values (outputs are written in-place).

    Examples
    --------
    .. code-block:: python

        >>> import numba
        >>> import jax.numpy as jnp
        >>> import jax
        >>>
        >>> @numba.njit
        ... def add_kernel(x, y, out):
        ...     for i in range(out.size):
        ...         out[i] = x[i] + y[i]
        >>>
        >>> kernel = numba_kernel(
        ...     add_kernel,
        ...     outs=jax.ShapeDtypeStruct((64,), jnp.float32),
        ... )
        >>>
        >>> a = jnp.arange(64, dtype=jnp.float32)
        >>> b = jnp.ones(64, dtype=jnp.float32)
        >>> result = kernel(a, b)
        >>>
        >>> # Multiple outputs
        >>> @numba.njit
        ... def split_kernel(x, out1, out2):
        ...     for i in range(out1.size):
        ...         out1[i] = x[i] * 2
        ...         out2[i] = x[i] * 3
        >>>
        >>> kernel = numba_kernel(
        ...     split_kernel,
        ...     outs=[
        ...         jax.ShapeDtypeStruct((64,), jnp.float32),
        ...         jax.ShapeDtypeStruct((64,), jnp.float32),
        ...     ],
        ... )
        >>> out1, out2 = kernel(x)
        >>>
        >>> # Use with jax.jit
        >>> @jax.jit
        ... def f(a, b):
        ...     return kernel(a, b)
        >>>
        >>> # Use parallel Numba
        >>> @numba.njit(parallel=True)
        ... def parallel_add_kernel(x, y, out):
        ...     for i in numba.prange(out.size):
        ...         out[i] = x[i] + y[i]
    """
    if not numba_installed:
        raise ImportError('Numba is required to compile the CPU kernel for the custom operator.')

    from numba.core.registry import CPUDispatcher

    # output information
    out_info, out_treedef = abstract_arguments(outs)
    output_shapes, output_dtypes = _normalize_shapes_and_dtypes(
        tuple(out.shape for out in out_info),
        tuple(out.dtype for out in out_info),
        'output',
    )
    # Use an explicit ``raise`` rather than ``assert`` so the check survives
    # ``python -O`` (which strips assertions) (L14).
    if not isinstance(kernel, CPUDispatcher):
        raise TypeError('The kernel must be a Numba JIT-compiled function (numba.njit).')

    # Pin row-major layouts so XLA is contractually required to hand the handler
    # C-contiguous buffers; the callback reshapes by ``dims`` only and cannot
    # recover a non-default layout from ``XLA_FFI_Buffer`` (M4).  ``ffi_call``
    # takes layouts in major-to-minor order, so row-major is the natural
    # ``range(ndim)`` (it reverses these to XLA's minor-to-major internally).
    output_layouts = tuple(tuple(range(len(out.shape))) for out in out_info)

    def call(*ins):
        # input information
        in_info, _ = abstract_arguments(ins)
        input_shapes, input_dtypes = _normalize_shapes_and_dtypes(
            tuple(inp.shape for inp in in_info),
            tuple(inp.dtype for inp in in_info),
            'input',
        )
        input_layouts = tuple(tuple(range(len(shape))) for shape in input_shapes)

        # register FFI target
        target_name, out_types = _register_numba_cpu_ffi_target(
            kernel, input_shapes, input_dtypes, output_shapes, output_dtypes,
        )
        _NUMBA_CPU_FFI_HANDLES[target_name]._compile(
            tuple(zip(input_dtypes, map(len, input_shapes))),
            tuple(zip(output_dtypes, map(len, output_shapes))),
        )

        # call FFI with typed FFI protocol
        results = jax.ffi.ffi_call(
            target_name,
            out_types,
            input_output_aliases=input_output_aliases,
            vmap_method=vmap_method,
            input_layouts=list(input_layouts),
            output_layouts=list(output_layouts),
        )(*ins)
        return jax.tree.unflatten(out_treedef, results)

    return call
