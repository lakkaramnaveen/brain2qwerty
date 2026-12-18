"""Batch-time removal of a cortical region's signal subspace (motor or control).

``ProjectedMegExtractor`` reads the same feature cache as the plain
``MegExtractor`` (its ``_get_data`` delegates to an inner MegExtractor with the
identical config, so the cache uid is unchanged) and applies each recording's
rank-reducing projector to every window *before* the baseline correction and
the clamp, i.e. in the cache's scaled units, as planned in
paper/source_localization.md. Projectors come from
source_localization/build_projectors.py (one .npz per recording, keyed
``<subject dir>_<session dir>_<file stem>``); index.json, written by
source_localization/projector_index.py, maps each timeline to its key.
"""

from __future__ import annotations

import json
import typing as tp
from pathlib import Path

import numpy as np
import pydantic

from neuralset.base import TimedArray
from neuralset.extractors.neuro import MegExtractor

PROJECTOR_DIR = str(Path.home() / "brain2qwerty_data" / "localization" / "projectors")


def timeline_fields(timeline: str) -> dict[str, str]:
    """'Pinet2024Meg:session=1,subject=S1,task=block1' -> {'session': '1', ...}"""
    return dict(kv.split("=", 1) for kv in timeline.split(":", 1)[1].split(","))


class ProjectedMegExtractor(MegExtractor):
    """MegExtractor whose windows are multiplied by a per-recording projector."""

    projection: str  # e.g. "motor_10", "control_20", "ssp_0"
    projector_dir: str = PROJECTOR_DIR

    _base: MegExtractor = pydantic.PrivateAttr()
    _ops: dict = pydantic.PrivateAttr(default_factory=dict)
    _index: dict = pydantic.PrivateAttr(default_factory=dict)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        cfg = self.model_dump()  # (exca's dump ignores ``exclude``)
        for k in ("projection", "projector_dir"):
            cfg.pop(k, None)
        cfg["name"] = "MegExtractor"  # the dump names the subclass
        # exca merges MneRaw's default infra (version="1", ...) only for the class
        # owning the decorated _get_data: rebuild it from that default plus the
        # fields set explicitly, so the inner cache uid equals the plain one.
        default = MegExtractor.model_fields["infra"].default
        infra = {k: getattr(default, k) for k in type(default).model_fields}
        infra.update({k: getattr(self.infra, k) for k in self.infra.model_fields_set})
        cfg["infra"] = infra
        self._base = MegExtractor(**cfg)

    def _exclude_from_cache_uid(self) -> list[str]:
        return super()._exclude_from_cache_uid() + ["projection", "projector_dir"]

    def _get_data(self, events):  # type: ignore[override]
        # Not decorated: the inner extractor's infra serves the shared cache.
        yield from self._base._get_data(events)

    def __getstate__(self):  # projectors are reloaded lazily in each worker
        state = super().__getstate__()
        priv = dict(state.get("__pydantic_private__") or {})
        priv["_ops"] = {}
        state["__pydantic_private__"] = priv
        return state

    def recording_key(self, timeline: str) -> str:
        if not self._index:
            self._index = json.loads((Path(self.projector_dir) / "index.json").read_text())
        t = timeline_fields(timeline)
        return self._index[f"{t['subject']}|{t['session']}|{t['task']}"]

    def projector(self, timeline: str, ch_names: list[str]) -> np.ndarray:
        key = self.recording_key(timeline)
        op = self._ops.get(key)
        if op is None:
            path = Path(self.projector_dir) / f"{key}.npz"
            if not path.exists():
                raise FileNotFoundError(f"No projector for {key}: run scripts_mac/run_projectors.sh")
            with np.load(path) as z:
                names = [str(n) for n in z["ch_names"]]
                M = z[self.projection]
            idx = [names.index(n) for n in ch_names]  # align to the cached channel order
            op = np.ascontiguousarray(M[np.ix_(idx, idx)], dtype=np.float32)
            self._ops[key] = op
        return op

    def _get_timed_array(self, event, start: float, duration: float) -> TimedArray:
        # Same as MneRaw._get_timed_array, plus the projection before baseline/clamp.
        start += self.offset
        window_start, window_stop = start, start + duration
        if self.baseline is not None:
            window_start = min(window_start, start + self.baseline[0])
            window_stop = max(window_stop, start + self.baseline[1])

        ta = next(self._get_data([event]))
        freq, ch_names = ta.frequency, ta.ch_names
        ta = ta.with_start(event.start)
        tdata = ta.overlap(start=window_start, duration=window_stop - window_start)
        tdata.data = self.projector(event.timeline, ch_names) @ np.asarray(tdata.data, dtype=np.float32)
        if self.scale_factor is not None:
            tdata.data = tdata.data * self.scale_factor
        if self.baseline is not None:
            base = tdata.overlap(start + self.baseline[0], self.baseline[1] - self.baseline[0]).data
            if base.size:
                tdata.data = tdata.data - base.mean(1, keepdims=True)
        tdata = tdata.overlap(start=start, duration=duration)

        channel_idx = self._get_channels(ch_names)
        timed_out = TimedArray(frequency=freq, start=start, duration=duration)
        out = np.zeros((max(self._channels.values()) + 1, timed_out.data.shape[-1]), dtype=np.float32)
        if tdata.start == start and tdata.duration == duration:
            timed_out = tdata
        else:
            timed_out += tdata
        if self.clamp is not None:
            timed_out.data = np.clip(timed_out.data, a_min=-self.clamp, a_max=self.clamp)
        out[channel_idx, :] = timed_out.data
        timed_out.start -= self.offset
        timed_out.data = out
        return timed_out
