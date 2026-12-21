"""Scoped, bounded ownership of common imaging inputs; no numerical model changes."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_ACTIVE = ContextVar("imaging_session", default=None)


def current_session():
    return _ACTIVE.get()


def shared_cache(device):
    session = current_session()
    return None if session is None else session.raster_cache(device)


class ImagingSession:
    """One device and immutable source set, shared by sequential acquisition jobs.

    The context is only an adapter for existing CLI entry points; the runner owns its lifetime
    explicitly. Source stat checks prevent reusing replaced data. Tensor evaluation graphs and
    stochastic engine state never enter these caches.
    """

    def __init__(self, cache_budget_bytes=2 << 30):
        if type(cache_budget_bytes) is not int or cache_budget_bytes < 0:
            raise ValueError("cache_budget_bytes must be a nonnegative integer")
        self.budget = cache_budget_bytes
        self._inputs = {}
        self._rasters = {}
        self._flow = OrderedDict()
        self._host = OrderedDict()
        self.host_bytes = 0
        self.host_hits = 0
        self.loads = 0
        self.device = None

    @contextmanager
    def activate(self):
        token = _ACTIVE.set(self)
        try:
            yield self
        finally:
            _ACTIVE.reset(token)

    def load(self, run, case, roles, device):
        from cardioforger.imaging.inputs import _load_inputs

        if self.device is not None and self.device != str(device):
            raise ValueError("An imaging session owns one device")
        self.device = str(device)
        folder = Path(case).resolve()
        if folder.is_file():
            folder = folder.parent
            case = folder
        path = folder / "case.npz"
        directory = getattr(run, "run", run)
        directory = Path(directory).resolve()
        files = (path, directory / "beat-manifest.json", directory / "beat-static.npz")
        signatures = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files)
        key = (str(directory), str(folder), tuple(sorted(roles.wall_bands_m().items())))
        entry = self._inputs.get(key)
        if entry is not None:
            if entry[0] != signatures:
                raise ValueError("Imaging source changed during the session; open a fresh session")
            return entry[1]
        result = _load_inputs(run, case, roles, device)
        self._inputs[key] = (signatures, result)
        self.loads += 1
        return result

    def cached(self, key, build):
        if key in self._host:
            self.host_hits += 1
            value, size = self._host.pop(key)
            self._host[key] = value, size
            return value
        value = build()
        size = sum(getattr(v, "nbytes", 0) for v in vars(value).values())
        snapshot = getattr(value, "_source_frame", None)
        if snapshot is not None:
            size += sum(getattr(v, "nbytes", 0) for v in vars(snapshot[1]).values())
        if size <= self.budget // 4:
            while self._host and self.host_bytes + size > self.budget // 4:
                _, (_, dropped) = self._host.popitem(last=False)
                self.host_bytes -= dropped
            self._host[key] = value, size
            self.host_bytes += size
        return value

    def raster_cache(self, device):
        from cardioforger.imaging.raster_cache import RasterCache

        if str(device) not in self._rasters:
            self._rasters[str(device)] = RasterCache(device, 3 * self.budget // 4)
        return self._rasters[str(device)]

    def flow_series(self, directory, device):
        from cardioforger.imaging.us.flow import FlowSeries

        key = (str(Path(directory).resolve()), str(device))
        if key not in self._flow:
            self._flow[key] = FlowSeries(directory, device)
        return self._flow[key]

    def stats(self):
        return {
            "input_loads": self.loads,
            "decoded_frame_cache_bytes": self.host_bytes,
            "decoded_frame_cache_hits": self.host_hits,
            "sources": len(self._inputs),
            "raster_caches": {k: v.stats() for k, v in self._rasters.items()},
            "flow_series": len(self._flow),
        }
