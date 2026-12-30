"""One CPU-thread setting for every HELIX run: GUI, CLI and API.

The setting is the number of threads for

* the space-charge FFT (:class:`linac_gen.pic.gpu_backend._CpuBackend`),
* the compiled kernels' OpenMP loops -- the CIC and TSC charge deposits and
  field gathers, the field-map sampler and the kick-drift steps of 3-D and
  1-D maps (``_pic_kernels``, ``_tsc_kernels``, ``_fieldmap_kernels``).

torch's own CPU work (the torch space-charge engine, ML surrogates, the
gradient, Bayesian and qNEHVI optimisers) stays on one thread while a run
lasts (:func:`run_scope`, :func:`sync_torch`): with more threads its last
bits change with the thread count -- torch splits long sums by thread, and on
Linux and Windows its FFT is Intel MKL's, threaded the same way.  A module that loads
torch and can be first imported inside a run calls :func:`sync_torch` right
after (tests/parallelization/test_threads.py checks every one).  The torch
space-charge engine keeps its speed: without a gradient its deposit,
gather and Green's function run on HELIX's threads with torch's numbers
(linac_gen.pic.torch.cpu_kernels).

It applies whatever the space-charge backend: on CUDA or MPS the FFT runs on
the GPU and the threads serve everything that stays on the CPU.

BLAS stays on one thread.  HELIX multiplies 6x6 and N x 6 matrices, too
small to split, and idle threaded-OpenBLAS workers keep spinning against the
threads above.  The GUI caps it at start-up; a run elsewhere limits it for
its duration (:func:`run_scope`).

Every result is the same for any thread count: the FFT gives scipy's
one-thread result (linac_gen.pic.fft_split), the gathers and the field-map
step compute each particle on its own, and the CIC and TSC deposits sum
every cell in the order of their one-thread loops
(tests/pic/test_deposit_threads.py, tests/pic/test_tsc_kernels_cpp.py,
tests/pic/test_fft_split.py,
tests/pic/test_thread_independence.py, tests/elements/test_fieldmap_step.py,
tests/elements/test_fieldmap1d_step.py).

Where the number comes from, first match wins: :func:`set_threads` (the GUI
"CPU threads" control, the CLI ``--threads`` option, scripts), the
``HELIX_THREADS`` environment variable, ``OMP_NUM_THREADS`` (unless the GUI
set it -- its own cap for third-party code, marked by ``HELIX_GUI_OMP_CAP``),
every CPU the process may use.
"""
from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import sys
import threading
import time

_log = logging.getLogger(__name__)

#: Environment variable read when :func:`set_threads` was not called; also
#: what :func:`set_threads` writes, so processes started later inherit it.
ENV = "HELIX_THREADS"

#: Set to "1" by the GUI when it sets OMP_NUM_THREADS itself (a cap for
#: third-party code in GUI threads): HELIX's own threads then ignore it.
GUI_OMP_CAP = "HELIX_GUI_OMP_CAP"

#: The largest count accepted (a typo such as --threads 100000 would ask
#: the OpenMP runtime for teams it cannot start).
MAX_THREADS = 1024

#: The compiled modules whose OpenMP loops take the setting.
KERNEL_MODULES = ("linac_gen._pic_kernels", "linac_gen._tsc_kernels",
                  "linac_gen._fieldmap_kernels", "linac_gen._rfq_td_kernels",
                  "linac_gen._slice_map_kernels")

#: Limit BLAS to one thread for the duration of a run (:func:`run_scope`).
LIMIT_BLAS_IN_RUNS = True

#: torch's CPU thread count in a run's thread while the run lasts.
TORCH_THREADS_IN_RUNS = 1

_lock = threading.Lock()
_setting: int | None = None        # None: not set here (environment, else all)
_requested: int | None = None      # what set_threads asked: None = "all"
_env_before: tuple | None = None   # (HELIX_THREADS,) before set_threads
_warned: set[str] = set()
_tls = threading.local()           # per thread: run depth, torch's count before


def available_threads() -> int:
    """The number of CPUs this process may run on."""
    count = getattr(os, "process_cpu_count", None)       # Python 3.13+
    if count is not None:
        n = count()
        if n:
            return int(n)
    try:
        return len(os.sched_getaffinity(0))              # Linux
    except (AttributeError, OSError):
        return int(os.cpu_count() or 1)


def parse_threads(value) -> int | None:
    """``"all"``, ``0`` or ``None`` -> ``None`` (every CPU); an integer from
    1 to :data:`MAX_THREADS` (or its string) -> that integer.  Anything else
    raises :class:`ValueError`."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("all", "0"):
            return None
        try:
            value = int(text)
        except ValueError:
            raise ValueError(f"threads must be 'all' or a positive integer, "
                             f"got {value!r}") from None
    if isinstance(value, bool) or not hasattr(value, "__index__"):
        raise ValueError(f"threads must be 'all' or a positive integer, "
                         f"got {value!r}")
    n = int(value)
    if n == 0:
        return None
    if n < 0:
        raise ValueError(f"threads must be 'all' or a positive integer, "
                         f"got {value!r}")
    if n > MAX_THREADS:
        raise ValueError(f"threads must be at most {MAX_THREADS}, got {n}")
    return n


def _resolve(n: int | None) -> int:
    return available_threads() if n is None else n


def _from_environment() -> tuple[str, int | None]:
    """(source, count asked for) from the environment."""
    raw = os.environ.get(ENV)
    if raw:
        try:
            return "env", parse_threads(raw)
        except ValueError:
            _warn_once("env", "ignoring %s=%r: not 'all' or an integer from "
                       "1 to %d", ENV, raw, MAX_THREADS)
    raw = os.environ.get("OMP_NUM_THREADS")
    if raw and os.environ.get(GUI_OMP_CAP) != "1":
        try:
            # a list ("4,2") gives the outermost level
            n = parse_threads(raw.split(",")[0])
            if n is not None:
                return "omp", n
        except ValueError:
            pass
    return "all", None


def get_threads() -> int:
    """The thread count HELIX uses now."""
    if _setting is not None:
        return _setting
    return _resolve(_from_environment()[1])


def thread_source() -> str:
    """Where :func:`get_threads` takes its number from: ``"set"``,
    ``"env"`` (HELIX_THREADS), ``"omp"`` (OMP_NUM_THREADS) or ``"all"``."""
    if _setting is not None:
        return "set"
    return _from_environment()[0]


def requested_threads() -> int | None:
    """The count asked for -- ``None`` when it is "all" (every CPU) -- as
    opposed to :func:`get_threads`, the count in use."""
    if _setting is not None:
        return _requested
    return _from_environment()[1]


#: A CPU FFT of P grid points uses at most about sqrt(P / FFT_TEAM_POINTS)
#: threads of the setting: every thread costs a fixed time in each of the
#: transform's passes, so the best count grows as the square root of the
#: size (measured on a 14-core Mac, 2026-10-12: a solve on a 48^3 grid is
#: fastest on 4 FFT threads, 2.3 ms, against 3.1 ms on 14; 10 at 80^3).
FFT_TEAM_POINTS = 50_000


def fft_threads(points: int | None = None) -> int:
    """Threads for a CPU FFT: ``LINAC_GEN_FFT_WORKERS`` when set (scipy's
    convention, -1 = every CPU), else the setting -- for a transform of
    ``points`` grid points at most about sqrt(points / FFT_TEAM_POINTS) of
    them.  (A transform smaller than ``fft_split.MIN_POINTS`` runs on one.)
    The thread count never changes a result (linac_gen.pic.fft_split)."""
    raw = os.environ.get("LINAC_GEN_FFT_WORKERS")
    if raw:
        try:
            n = int(raw)
        except ValueError:
            n = 0
        if n > 0:
            return n
        if n < 0:
            return max(1, (os.cpu_count() or 1) + 1 + n)
    n = get_threads()
    if points is not None:
        team = int(math.sqrt(max(int(points), 0) / FFT_TEAM_POINTS) + 0.5)
        n = max(1, min(n, team))
    return n


def set_threads(value="all") -> int:
    """Use ``value`` threads (``"all"``: every CPU) for HELIX in this process
    and in the processes it starts from now on; returns the count.

    Takes effect at once: the compiled kernels at their next call, the FFT
    at its next transform.  The results do not depend on the count.
    """
    n = parse_threads(value)
    global _setting, _requested, _env_before
    with _lock:
        if _env_before is None:
            _env_before = (os.environ.get(ENV),)
        _setting = _resolve(n)
        _requested = n
        os.environ[ENV] = "all" if n is None else str(n)
        count = _setting
    sync_kernels()
    return count


def reset_threads() -> None:
    """Undo :func:`set_threads`: ``HELIX_THREADS`` back to what it was before
    the first call, and the count back to the environment (else every CPU)."""
    global _setting, _requested, _env_before
    with _lock:
        _setting = _requested = None
        if _env_before is not None:
            (env,) = _env_before
            if env is None:
                os.environ.pop(ENV, None)
            else:
                os.environ[ENV] = env
            _env_before = None
    sync_kernels()


def environment_without_mirror() -> dict:
    """``os.environ`` as it would be without :func:`set_threads`'s copy in
    ``HELIX_THREADS`` -- for a process that must start afresh (the GUI
    relaunching itself after an update)."""
    env = dict(os.environ)
    if _env_before is not None:
        (orig,) = _env_before
        if orig is None:
            env.pop(ENV, None)
        else:
            env[ENV] = orig
    return env


def sync_kernels() -> int:
    """Hand the current count to every compiled kernel module already
    imported; returns the count.  Importers call this right after loading a
    kernel module (they cannot be imported from here: on macOS their OpenMP
    symbols bind to the libomp that torch has loaded, so torch must come
    first)."""
    n = get_threads()
    for name in KERNEL_MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        setter = getattr(mod, "set_num_threads", None)
        if setter is None:
            _warn_once(name, "%s was built before thread control "
                       "(2026-10-11): its loops use the OpenMP default "
                       "(1 thread in the GUI), and the CIC deposit's last "
                       "bits depend on the thread count.  Rebuild it.", name)
            continue
        setter(n)
    return n


def kernel_threads() -> dict:
    """Each loaded kernel module's thread count."""
    out = {}
    for name in KERNEL_MODULES:
        mod = sys.modules.get(name)
        if mod is not None:
            getter = getattr(mod, "get_num_threads", None)
            out[name.rsplit(".", 1)[1]] = (
                int(getter()) if getter is not None
                else "OpenMP default (built before thread control)")
    return out


def apply_in_this_thread() -> int:
    """Hand the setting to the kernels (they read it process-wide, from any
    thread); returns the count."""
    return sync_kernels()


def _set_torch_threads(n: int):
    """torch's thread count set to ``n``: in the calling thread (torch keeps
    one per thread) and as torch's default for threads that have not used
    torch yet.  Returns the calling thread's previous count, or None."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        prev = int(torch.get_num_threads())
        torch.set_num_threads(n)        # also when equal: sets the default
        return prev
    except Exception as exc:                       # noqa: BLE001
        _warn_once("torch", "could not set torch's thread count: %s", exc)
        return None


def _torch_threads():
    torch = sys.modules.get("torch")
    return int(torch.get_num_threads()) if torch is not None else None


def sync_torch() -> None:
    """While a run lasts in the calling thread, torch's CPU work in this
    thread on :data:`TORCH_THREADS_IN_RUNS` thread; the run's end restores
    the count torch had.  :func:`run_scope` calls it, and so do the modules
    that load torch, for a run that is the first to load it (a fresh CLI
    process).  Elsewhere it does nothing."""
    if (getattr(_tls, "depth", 0)
            and getattr(_tls, "torch_before", None) is None):
        _tls.torch_before = _set_torch_threads(TORCH_THREADS_IN_RUNS)


@contextlib.contextmanager
def run_scope():
    """For one run: the setting handed to the kernels, torch's CPU work in
    this thread on one thread (:func:`sync_torch`) and BLAS on one thread
    (:func:`_blas_one_thread`), both restored afterwards (a BLAS pool the
    whole process shares when the last overlapping run ends).  Yields what
    the run uses, read in its own thread (the results file records it)."""
    n = apply_in_this_thread()
    _tls.depth = getattr(_tls, "depth", 0) + 1
    try:
        sync_torch()
        info = {"threads": n, "source": thread_source(),
                "fft": fft_threads(), "kernels": kernel_threads(),
                "torch": _torch_threads()}
        with _blas_one_thread() as blas:
            info["blas"] = blas
            yield info
            # what the run ended with (kernel modules and torch loaded by
            # the run take their counts as they load)
            info["kernels"] = kernel_threads()
            info["torch"] = _torch_threads()
    finally:
        _tls.depth -= 1
        if _tls.depth == 0:
            before, _tls.torch_before = getattr(_tls, "torch_before",
                                                None), None
            if before is not None:
                _set_torch_threads(before)


def in_run_scope(fn):
    """Decorator: ``fn`` runs inside :func:`run_scope`; a result object that
    takes attributes gets ``threads_info``."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with run_scope() as info:
            result = fn(*args, **kwargs)
        try:
            if getattr(result, "threads_info", None) is None:
                result.threads_info = info
        except (AttributeError, TypeError):
            pass
        return result
    return wrapper


_blas_lock = threading.Lock()
_blas_depth = 0                     # runs inside, over every thread
_blas_shared = []                   # (library, count before, scope) of the
#                                     process-wide pools held while runs last
_blas_scope = {}                    # library path -> "process" or "thread"
_blas_controller = None             # threadpoolctl's view of the libraries
_blas_controller_time = 0.0
#: Seconds a threadpoolctl library scan is reused (a scan costs about a
#: millisecond; a BLAS library loaded later is picked up within this time).
BLAS_RESCAN_S = 5.0


class _BlasHold:
    """One thread's hold on BLAS: how many of its runs are inside, what the
    first of them recorded, and the per-thread libraries it changed."""

    __slots__ = ("depth", "held", "own")

    def __init__(self):
        self.depth = 0
        self.held = None
        self.own = []


@contextlib.contextmanager
def _blas_one_thread():
    """BLAS on one thread in the calling thread while its run lasts; yields
    1, or ``None`` when that could not be held.

    How each library's limit acts is read from the library
    (:func:`_limit_blas`).  A library limited per thread (threadpoolctl 3.7
    and later limit MKL, and OpenBLAS built on OpenMP, in the calling thread
    only) is limited in each run's own thread and restored when that run
    ends.  A library with one pool for the whole process (OpenBLAS built
    with pthreads or Windows threads; every library under threadpoolctl 3.6
    and older) is limited by the first of overlapping runs (two threads) and
    restored when the last of them ends.  A run nested in another in the
    same thread takes the outer run's limit; the thread's limit is lifted
    when its last run ends, in whichever order its runs end."""
    global _blas_depth
    if not LIMIT_BLAS_IN_RUNS:
        yield None
        return
    hold = getattr(_tls, "blas", None)
    if hold is None:
        hold = _tls.blas = _BlasHold()
    with _blas_lock:
        if hold.depth == 0:
            limit = _limit_blas()
            _blas_depth += 1
            hold.held = limit.held if limit is not None else None
            hold.own = []
            if limit is not None:
                hold.own = [c for c in limit.changed if c[2] == "thread"]
                _blas_shared.extend(c for c in limit.changed
                                    if c[2] != "thread")
        hold.depth += 1
        held = hold.held
    try:
        yield held
    finally:
        with _blas_lock:            # the entering thread's hold, wherever
            hold.depth -= 1         # the run ends
            if hold.depth == 0:
                _restore_blas(hold.own)
                hold.own = []
                _blas_depth -= 1
                if _blas_depth == 0:
                    _restore_blas(_blas_shared)
                    _blas_shared.clear()


def _pool_controller():
    """threadpoolctl's view of the loaded thread pools, rescanned at most
    every :data:`BLAS_RESCAN_S` seconds; None without threadpoolctl."""
    global _blas_controller, _blas_controller_time
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        return None
    now = time.monotonic()
    if (_blas_controller is None
            or now - _blas_controller_time > BLAS_RESCAN_S):
        _blas_controller = ThreadpoolController()
        _blas_controller_time = now
    return _blas_controller


class _BlasLimit:
    """What :func:`_limit_blas` changed: ``changed`` holds (library, count
    before, "process" or "thread"); ``held`` is 1 when every BLAS library
    runs one thread in the calling thread, None when one does not or when
    threadpoolctl sees none (Apple's Accelerate)."""

    def __init__(self):
        self.changed = []
        self.held = 1

    def restore_original_limits(self):
        """Put back what was changed (a per-thread library from the thread
        that limited it)."""
        _restore_blas(self.changed)
        self.changed = []


def _limit_blas():
    """Every BLAS library on one thread as the calling thread sees it: a
    :class:`_BlasLimit`, or None without threadpoolctl.

    The BLAS libraries only: a limit over every library would also reset
    OpenMP's count, torch's among them, in the thread that restores it (an
    OpenBLAS built on OpenMP is itself limited through the calling thread's
    OpenMP count from threadpoolctl 3.7).  A library is classified the
    first time it is held, by reading its count from a new thread before
    and after setting it here: the count moves there too when the library
    has one pool for the process."""
    try:
        controller = _pool_controller()
        if controller is None:
            _warn_once("threadpoolctl", "threadpoolctl is not installed: "
                       "BLAS keeps its own thread count during runs")
            return None
        libs = list(controller.select(user_api="blas").lib_controllers)
    except Exception as exc:                       # noqa: BLE001
        _warn_once("blas", "could not limit BLAS threads: %s", exc)
        return None
    limit = _BlasLimit()
    if not libs:
        limit.held = None                           # nothing seen to hold
    try:
        for lib in libs:
            try:
                if not _hold_one(lib, limit.changed):
                    limit.held = None
            except Exception as exc:               # noqa: BLE001
                limit.held = None
                _warn_once("blas", "could not limit BLAS threads: %s", exc)
    except BaseException:           # Ctrl-C while limiting: undo, re-raise
        limit.restore_original_limits()
        raise
    return limit


def _hold_one(lib, changed):
    """``lib`` on one thread as the calling thread sees it; False when it
    could not be read or held.  The change goes into ``changed`` before it
    is made, so it is put back whatever fails after it."""
    path = getattr(lib, "filepath", None)
    before = lib.get_num_threads()
    if before is None:
        _warn_once("blas-unread", "could not read the thread count of %s",
                   path)
        return False
    if before <= 1:
        return True
    scope = _blas_scope.get(path)
    elsewhere = _count_elsewhere(lib) if scope is None else None
    changed.append((lib, before, scope or "process"))
    _set_blas(lib, 1)
    if lib.get_num_threads() != 1:
        _set_blas(lib, before)
        changed.pop()
        _warn_once("blas-held", "could not hold %s on one thread during runs",
                   path)
        return False
    if scope is None:
        after = _count_elsewhere(lib)
        if elsewhere is not None and after is not None:   # else: shared
            scope = "thread" if after == elsewhere else "process"
            _blas_scope[path] = scope
            changed[-1] = (lib, before, scope)
    return True


def _set_blas(lib, n):
    """One BLAS library's thread count set from the calling thread.

    threadpoolctl 3.8 lets one thread at a time set an OpenBLAS pool the
    whole process shares: the first thread that sets it, until it lets go
    or ends; the others are quietly ignored.  The pool is taken for the
    change and let go of at once, so a run's limit and its restore act
    from whichever thread runs them, and no HELIX thread keeps it."""
    let_go = getattr(type(lib), "clear_controlling_thread", None)
    taken = False
    if let_go is not None:
        with contextlib.suppress(Exception):
            let_go(force=True)
            taken = True
    try:
        lib.set_num_threads(n)
    finally:
        if taken:
            with contextlib.suppress(Exception):
                let_go()


def _restore_blas(changed):
    """Each (library, count before, scope) in ``changed`` put back, the
    last changed first."""
    for lib, before, _scope in reversed(changed):
        try:
            _set_blas(lib, before)
        except Exception as exc:                   # noqa: BLE001
            _warn_once("blas-restore", "could not restore BLAS threads: %s",
                       exc)


def _count_elsewhere(lib):
    """``lib``'s thread count read from a new thread (None if unread)."""
    seen = []
    try:
        probe = threading.Thread(target=_read_count, args=(lib, seen),
                                 name="helix-blas-probe", daemon=True)
        probe.start()
        probe.join(5.0)
    except Exception:                              # noqa: BLE001
        return None                 # no thread to read from (shutting down)
    return seen[0] if seen else None


def _read_count(lib, seen):
    try:
        seen.append(lib.get_num_threads())
    except Exception:                              # noqa: BLE001
        seen.append(None)


def hold_torch_at_one_here() -> None:
    """torch's CPU work in the calling thread on one thread from now on,
    leaving torch's default for other threads alone: the OpenMP count of
    this thread only (torch.set_num_threads would set the default too),
    after torch has set up this thread (else it would overwrite it).  For
    HELIX's own pool threads (linac_gen.pic.torch.cpu_kernels.parallel)."""
    torch = sys.modules.get("torch")
    if torch is None or torch.get_num_threads() == 1:
        return
    try:
        controller = _pool_controller()
        if controller is not None:
            controller.select(user_api="openmp").limit(limits=1)
    except Exception:                              # noqa: BLE001
        pass
    if torch.get_num_threads() != 1:               # no OpenMP runtime seen
        torch.set_num_threads(1)


def worker_threads(n_workers: int) -> int:
    """Threads for each of ``n_workers`` processes sharing the setting:
    ``max(1, threads // n_workers)``."""
    return max(1, get_threads() // max(1, int(n_workers)))


def init_worker(threads: int) -> None:
    """Pool-worker initializer: this process uses ``threads`` threads."""
    set_threads(threads)


def _warn_once(key: str, msg: str, *args) -> None:
    if key in _warned:
        return
    _warned.add(key)
    _log.warning(msg, *args)
