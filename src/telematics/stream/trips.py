"""Split a stream of readings into trips.

A new trip starts when a vehicle has been silent for longer than `gap_s` (default 120 s), going
by the readings' own timestamps (event time), not by when they arrived. So a replay of old data,
or a car that was offline for a while and uploads late, is split the same way as live data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime


def trip_id_for(vehicle_id: str, start_ms: int) -> str:
    start = datetime.fromtimestamp(start_ms / 1000, tz=UTC)
    return f"{vehicle_id}-{start:%Y%m%dT%H%M%S}"


@dataclass
class _VehicleState:
    trip_id: str
    start_ms: int
    last_ms: int


@dataclass
class TripSplitter:
    gap_s: float = 120.0
    vehicles: dict[str, _VehicleState] = field(default_factory=dict)

    def assign(self, vehicle_id: str, ts_ms: int) -> tuple[str, bool]:
        """Trip id for this reading, and whether it started a new trip."""
        state = self.vehicles.get(vehicle_id)
        gap_ms = self.gap_s * 1000
        if state is None or ts_ms - state.last_ms > gap_ms or ts_ms < state.start_ms - gap_ms:
            state = _VehicleState(trip_id_for(vehicle_id, ts_ms), ts_ms, ts_ms)
            self.vehicles[vehicle_id] = state
            return state.trip_id, True
        state.last_ms = max(state.last_ms, ts_ms)
        return state.trip_id, False

    def restore(self, vehicle_id: str, trip_id: str, start_ms: int, last_ms: int) -> None:
        """After a restart, carry on the trips that were open (read back from the database)."""
        self.vehicles[vehicle_id] = _VehicleState(trip_id, start_ms, last_ms)
