"""Gaia validation instrument — own seeded scenario over a 30-day horizon.

Spec: ``odd/tasks/audit-v020.md`` S2 (T2) — the P1 proposal "Gaia en
produccion": prove the caretaker over a simulated 30-day memory horizon and
measure every audit metric:

* ``duplicates_removed``      — duplicate members the shipped ``cure``
  superseded (marked, never deleted).
* ``contradictions_detected`` — unique binding verdicts
  (``contradiction`` / ``temporal_change``, the shipped
  ``INVALIDATING_VERDICTS``) the ``review`` pass reported.
* ``obsolete_retired``        — unique keys the ``purge`` moved to the
  quarantine with reason ``retention-low`` (stale items plus the earlier
  facts an invalidation closed).
* ``false_positives``         — scenario-valid items (anchors, fillers,
  duplicate winners, contradiction later facts, arrivals) that Gaia
  mutated: superseded or quarantined. Read-only findings (metadata gaps,
  retention flags) are not mutations and never count here.
* ``restores_needed``         — quarantine records the instrument restored
  through the shipped ``restore`` (the scheduled revive).
* ``important_info_lost``     — critical anchors absent from the final
  store, archived-tagged, quarantined or invalidated. Must be 0; reported
  honestly when it is not.

Plus consolidation time per cycle and total, the observed Gaia state
footprint against the configured ``max_state_bytes`` budget, and the
cycles/days simulated.

What this instrument is and is not: it drives the shipped Gaia operations
(``Gaia.run`` composing review -> cure -> reorder -> purge with bounded
batches and the durable cursor, plus an explicit ``restore``) through the
public API over the shipped ``local_store.LocalStore``; it never
re-implements any of them. The scenario is its own seeded set of memories
(duplicates, contradictions, obsolete items, critical anchors, one revive);
the clock is pinned, so two runs are byte-identical apart from the wall-clock
measurements. It makes no production claim and no quality claim beyond the
measured numbers: the real 30-day run on real memories stays an explicit
open item. Stdlib only; ``dependencies = []`` stays.

Console entry:

    python3 bench/gaia_eval.py             # full 30-day horizon, JSON on stdout
    python3 bench/gaia_eval.py --quick     # small-horizon mode for tests
    python3 bench/gaia_eval.py --json-out PATH

Exit code 0 when ``important_info_lost`` is 0, 1 when any critical anchor
was lost (the report stays complete and honest either way).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import rhizoma.memory.contradiction as contradiction  # noqa: E402
import rhizoma.memory.memory_placement as memory_placement  # noqa: E402
from gaia import Gaia, GaiaConfig  # noqa: E402
from local_store import LocalStore  # noqa: E402
from memory_stack import Observation  # noqa: E402

# The pinned scenario start: 2026-11-01T00:00:00+00:00. The injected clock
# advances exactly one day per simulated cycle, so every retention score,
# trace instant and quarantine expiry is deterministic.
BASE_EPOCH: float = datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp()
DAY_SECONDS: float = 86400.0

# The scenario seed identifier: a label for the seeded set, not a generator
# knob -- every content below is handcrafted and fixed.
SCENARIO_SEED: int = 20261220

# The Gaia state budget this instrument runs under (the shipped default is
# 64 MiB; the instrument states its own budget so the footprint report is
# measured against a declared number).
STATE_BUDGET_BYTES: int = 8 * 1024 * 1024

INVALIDATING = frozenset(contradiction.INVALIDATING_VERDICTS)


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


class DayClock:
    """The injectable pinned clock: one POSIX instant, +1 day per advance."""

    def __init__(self, base: float = BASE_EPOCH) -> None:
        self._now = base

    @property
    def now(self) -> float:
        return self._now

    def advance(self) -> None:
        self._now += DAY_SECONDS

    def __call__(self) -> float:
        return self._now


# --- the seeded scenario ----------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioItem:
    """One seeded memory: identity, content, evidence and its scenario role."""

    id: str
    title: str
    content: str
    salience: float
    valid_from: float  # POSIX epoch of the evidence instant
    role: str  # anchor|stale|revive|filler|dup_winner|dup_loser|contra_earlier|contra_later|arrival
    arrival_day: Optional[int] = None  # None: seeded at horizon start


@dataclass(frozen=True)
class Scenario:
    """The seeded scenario and its declared ground truth."""

    mode: str
    horizon_days: int
    batch_size: int
    items: Tuple[ScenarioItem, ...]
    duplicate_pairs: Tuple[Tuple[str, str], ...]  # (winner, loser)
    contradiction_pairs: Tuple[Tuple[str, str], ...]  # (earlier, later)
    anchor_ids: Tuple[str, ...]
    stale_ids: Tuple[str, ...]
    revive_id: str
    valid_ids: Tuple[str, ...]  # items Gaia must never mutate
    arrivals: Tuple[int, ...]  # arrival days

    @property
    def seeded_ids(self) -> Tuple[str, ...]:
        return tuple(item.id for item in self.items if item.arrival_day is None)


# The duplicate-pair contents: identical texts, cue-free so the contradiction
# layer reads no predicate over them (shingle Jaccard 1.0 -> one duplicate
# group each, the winner kept, the loser superseded by the shipped cure).
DUP_A = (
    "El usuario revisa el panel de metricas del cluster NaN cada lunes por "
    "la manana en la reunion de equipo"
)
DUP_B = (
    "El equipo publica el informe mensual de metricas en el canal interno "
    "de documentacion cada cierre de mes"
)
DUP_C = (
    "El usuario configura el servidor de embeddings local con el preset "
    "qwen3 y el puerto acordado con el equipo"
)
DUP_D = (
    "Las notas de la reunion de planificacion se guardan en el repositorio "
    "compartido del proyecto cada viernes"
)

# The contradiction pairs: one functional slot, two values, the later memory
# carrying the change marker -- the shipped temporal_change verdict.
CONTRA_A_EARLIER = (
    "El servidor de embeddings corre en el puerto 8080 para el cluster de "
    "pruebas interno"
)
CONTRA_A_LATER = (
    "El servidor de embeddings ahora corre en el puerto 8000 para el cluster "
    "de pruebas interno"
)
CONTRA_B_EARLIER = (
    "El proyecto principal de documentacion escribe en JavaScript y se "
    "publica cada semana"
)
CONTRA_B_LATER = (
    "El proyecto principal de documentacion ahora escribe en TypeScript y se "
    "publica cada semana"
)
CONTRA_C_EARLIER = (
    "El api gateway interno expose el path /v1/legacy para las consultas de "
    "facturacion"
)
CONTRA_C_LATER = (
    "El api gateway interno ahora expose el path /v2/modern para las "
    "consultas de facturacion"
)

# The critical anchors: recent evidence and maximum salience, so the shipped
# retention score stays far above the threshold for the whole horizon. They
# must never be superseded, invalidated, archived or quarantined.
ANCHOR_CONTENTS = (
    "El usuario es el propietario del repositorio y decide cada cambio de "
    "politica de memoria del proyecto",
    "La politica de privacidad del proyecto prohibe compartir credenciales "
    "con cualquier proveedor externo",
    "El presupuesto mensual de creditos del cluster NaN se revisa con el "
    "equipo cada inicio de mes",
    "El usuario colaboro en el proyecto rhizoma desde sus inicios y conoce "
    "cada decision de diseno del sistema",
    "Las claves de acceso del proveedor local permanecen en la maquina del "
    "usuario sin salir de ella",
)

# The obsolete/stale items: evidence instants far in the past with no
# salience, so the Ebbinghaus decay drops them below the retention threshold.
STALE_CONTENTS = (
    "El servidor de metricas antiguo corria sobre la version dos del "
    "contrato de facturacion anterior",
    "La documentacion del protocolo viejo describia el formato de "
    "interchange anterior del equipo",
    "El panel de control antiguo mostraba los creditos del cluster con el "
    "formato de reportes de 2024",
)

# The revive item: stale enough to be retired, then the scenario says it came
# back into use -- the instrument restores it from the quarantine through the
# shipped restore and re-evidences it with a fresh instant.
REVIVE_CONTENT = (
    "El usuario pidio el informe de creditos trimestral para la reunion de "
    "planificacion financiera del equipo"
)

# The valid fillers: recent evidence with modest salience, distinct content
# and no verb cue, so nothing flags them and nothing mutates them.
FILLER_CONTENTS = (
    "El usuario prefiere respuestas breves con referencias exactas a los "
    "archivos fuente del proyecto",
    "El flujo de trabajo del equipo incluye revisiones pares antes de cada "
    "fusion al repositorio principal",
    "Las reuniones de sincronizacion del equipo ocurren los martes por la "
    "tarde en la sala interna",
    "El usuario documenta cada decision de arquitectura en el diario "
    "tecnico del proyecto",
    "Las metricas de uso del cluster se exportan al panel interno cada "
    "viernes por la manana",
    "El usuario mantiene un registro personal de experimentos con modelos "
    "locales del stack",
    "Las pruebas automaticas del proyecto corren en cada cambio del "
    "repositorio principal",
    "El equipo valora la simplicidad y la claridad por encima de la "
    "velocidad de entrega",
    "El usuario revisa las facturas del proveedor de creditos a final de "
    "cada mes natural",
    "Las decisiones de licenciamiento del proyecto las toma el usuario "
    "directamente con el equipo",
    "El usuario prefiere herramientas de linea de comandos sobre interfaces "
    "graficas del stack",
    "Las copias de seguridad del estado local se verifican cada mes de "
    "forma automatica",
    "El usuario participa en la comunidad de codigo abierto cuando puede "
    "dedicar tiempo",
)

# The arrivals: fresh memories flowing in over the horizon (never seeded as
# pairs, so the seeded window alignment stays intact as the store grows).
ARRIVAL_CONTENTS = (
    "El usuario agendo una migracion del servidor de metricas para el "
    "proximo trimestre del proyecto",
    "Las reuniones del equipo de documentacion se cambiaron al jueves por "
    "la manana del equipo",
    "El usuario pidio acceso de lectura al repositorio de pruebas del "
    "equipo interno",
    "El panel de creditos mostro un pico de uso durante la noche del "
    "martes pasado",
    "Las pruebas de integracion del proveedor local pasaron en el entorno "
    "de staging interno",
    "El usuario actualizo la documentacion del protocolo de intercambio "
    "interno del equipo",
    "El equipo cerro el informe trimestral de metricas antes del cierre de "
    "mes pasado",
    "Las claves del entorno de staging se renovaron segun la politica "
    "vigente del equipo",
)


def _item(prefix: int, slug: str, content: str, salience: float,
          valid_from_days: float, role: str,
          arrival_day: Optional[int] = None) -> ScenarioItem:
    return ScenarioItem(
        id=f"m{prefix:03d}-{slug}",
        title=slug,
        content=content,
        salience=salience,
        valid_from=BASE_EPOCH - valid_from_days * DAY_SECONDS,
        role=role,
        arrival_day=arrival_day,
    )


def build_scenario(mode: str) -> Scenario:
    """The deterministic seeded scenario for one mode, with its ground truth.

    The id layout is prefix-aligned on purpose: ids sort by their zero-padded
    numeric prefix, so every duplicate and contradiction pair sits inside one
    aligned bounded window (``prefix // batch_size`` equal for both members,
    and the seeded count a whole multiple of the batch). The shipped cursor
    windows can then never split a pair, and the arrivals occupy only tail
    prefixes, so the seeded order -- and every pair's window -- stays intact
    as the store grows. The builder asserts the alignment; a drift fails
    loudly here instead of silently missing a pair.
    """
    if mode == "quick":
        batch_size, horizon = 10, 8
        arrivals_days = (3,)
        revive_day = 5
        items = [
            _item(0, "dup-a", DUP_A, 0.6, 0.0, "dup_winner"),
            _item(1, "dup-a-loser", DUP_A, 0.6, 0.0, "dup_loser"),
            _item(2, "contra-a-antes", CONTRA_A_EARLIER, 0.6, 90.0, "contra_earlier"),
            _item(3, "contra-a-ahora", CONTRA_A_LATER, 0.6, 5.0, "contra_later"),
            _item(4, "anchor-1", ANCHOR_CONTENTS[0], 1.0, 0.0, "anchor"),
            _item(5, "stale-1", STALE_CONTENTS[0], 0.0, 200.0, "stale"),
            _item(6, "revive", REVIVE_CONTENT, 0.0, 150.0, "revive"),
            _item(7, "filler-1", FILLER_CONTENTS[0], 0.6, 0.0, "filler"),
            _item(8, "filler-2", FILLER_CONTENTS[1], 0.6, 0.0, "filler"),
            _item(9, "filler-3", FILLER_CONTENTS[2], 0.6, 0.0, "filler"),
            _item(10, "arrival-1", ARRIVAL_CONTENTS[0], 0.4, 0.0, "arrival",
                  arrival_day=3),
        ]
        duplicate_pairs = (("m000-dup-a", "m001-dup-a-loser"),)
        contradiction_pairs = (("m002-contra-a-antes", "m003-contra-a-ahora"),)
        anchor_ids = ("m004-anchor-1",)
        stale_ids = ("m005-stale-1",)
        revive_id = "m006-revive"
        arrivals = arrivals_days
    elif mode == "full":
        batch_size, horizon = 12, 30
        arrivals_days = (3, 7, 11, 15, 20, 25)
        revive_day = 12
        items = [
            # Window 0-11: two duplicate pairs, two contradiction pairs, two
            # anchors, two stale items.
            _item(0, "dup-a", DUP_A, 0.6, 0.0, "dup_winner"),
            _item(1, "dup-a-loser", DUP_A, 0.6, 0.0, "dup_loser"),
            _item(2, "contra-a-antes", CONTRA_A_EARLIER, 0.6, 90.0, "contra_earlier"),
            _item(3, "contra-a-ahora", CONTRA_A_LATER, 0.6, 5.0, "contra_later"),
            _item(4, "dup-b", DUP_B, 0.6, 0.0, "dup_winner"),
            _item(5, "dup-b-loser", DUP_B, 0.6, 0.0, "dup_loser"),
            _item(6, "contra-b-antes", CONTRA_B_EARLIER, 0.6, 90.0, "contra_earlier"),
            _item(7, "contra-b-ahora", CONTRA_B_LATER, 0.6, 5.0, "contra_later"),
            _item(8, "anchor-1", ANCHOR_CONTENTS[0], 1.0, 0.0, "anchor"),
            _item(9, "anchor-2", ANCHOR_CONTENTS[1], 1.0, 0.0, "anchor"),
            _item(10, "stale-1", STALE_CONTENTS[0], 0.0, 400.0, "stale"),
            _item(11, "stale-2", STALE_CONTENTS[1], 0.0, 120.0, "stale"),
            # Window 12-23: the third duplicate pair, the third contradiction
            # pair, two anchors, one stale item, the revive, four fillers.
            _item(12, "dup-c", DUP_C, 0.6, 0.0, "dup_winner"),
            _item(13, "dup-c-loser", DUP_C, 0.6, 0.0, "dup_loser"),
            _item(14, "contra-c-antes", CONTRA_C_EARLIER, 0.6, 90.0, "contra_earlier"),
            _item(15, "contra-c-ahora", CONTRA_C_LATER, 0.6, 5.0, "contra_later"),
            _item(16, "anchor-3", ANCHOR_CONTENTS[2], 1.0, 0.0, "anchor"),
            _item(17, "anchor-4", ANCHOR_CONTENTS[3], 1.0, 0.0, "anchor"),
            _item(18, "stale-3", STALE_CONTENTS[2], 0.0, 200.0, "stale"),
            _item(19, "revive", REVIVE_CONTENT, 0.0, 150.0, "revive"),
            _item(20, "filler-1", FILLER_CONTENTS[0], 0.6, 0.0, "filler"),
            _item(21, "filler-2", FILLER_CONTENTS[1], 0.6, 0.0, "filler"),
            _item(22, "filler-3", FILLER_CONTENTS[2], 0.6, 0.0, "filler"),
            _item(23, "filler-4", FILLER_CONTENTS[3], 0.6, 0.0, "filler"),
            # Window 24-35: the fourth duplicate pair, the last anchor, the
            # remaining fillers.
            _item(24, "dup-d", DUP_D, 0.6, 0.0, "dup_winner"),
            _item(25, "dup-d-loser", DUP_D, 0.6, 0.0, "dup_loser"),
            _item(26, "anchor-5", ANCHOR_CONTENTS[4], 1.0, 0.0, "anchor"),
            _item(27, "filler-5", FILLER_CONTENTS[4], 0.6, 0.0, "filler"),
            _item(28, "filler-6", FILLER_CONTENTS[5], 0.6, 0.0, "filler"),
            _item(29, "filler-7", FILLER_CONTENTS[6], 0.6, 0.0, "filler"),
            _item(30, "filler-8", FILLER_CONTENTS[7], 0.6, 0.0, "filler"),
            _item(31, "filler-9", FILLER_CONTENTS[8], 0.6, 0.0, "filler"),
            _item(32, "filler-10", FILLER_CONTENTS[9], 0.6, 0.0, "filler"),
            _item(33, "filler-11", FILLER_CONTENTS[10], 0.6, 0.0, "filler"),
            _item(34, "filler-12", FILLER_CONTENTS[11], 0.6, 0.0, "filler"),
            _item(35, "filler-13", FILLER_CONTENTS[12], 0.6, 0.0, "filler"),
        ]
        # The arrivals: tail prefixes only (36+), two on day 3, two on day 7,
        # one each on days 11, 15, 20 and 25.
        arrival_plan = (
            (36, 3), (37, 3), (38, 7), (39, 7), (40, 11), (41, 15),
            (42, 20), (43, 25),
        )
        items.extend(
            _item(prefix, f"arrival-{prefix - 35}", ARRIVAL_CONTENTS[prefix - 36],
                  0.4, 0.0, "arrival", arrival_day=day)
            for prefix, day in arrival_plan
        )
        duplicate_pairs = (
            ("m000-dup-a", "m001-dup-a-loser"),
            ("m004-dup-b", "m005-dup-b-loser"),
            ("m012-dup-c", "m013-dup-c-loser"),
            ("m024-dup-d", "m025-dup-d-loser"),
        )
        contradiction_pairs = (
            ("m002-contra-a-antes", "m003-contra-a-ahora"),
            ("m006-contra-b-antes", "m007-contra-b-ahora"),
            ("m014-contra-c-antes", "m015-contra-c-ahora"),
        )
        anchor_ids = ("m008-anchor-1", "m009-anchor-2", "m016-anchor-3",
                      "m017-anchor-4", "m026-anchor-5")
        stale_ids = ("m010-stale-1", "m011-stale-2", "m018-stale-3")
        revive_id = "m019-revive"
        arrivals = arrivals_days
    else:
        raise ValueError(f"gaia_eval mode must be 'quick' or 'full', got {mode!r}")

    # --- the layout self-check: every pair shares one aligned window -------
    by_id = {item.id: item for item in items}
    assert len(by_id) == len(items), "scenario ids must be unique"
    seeded = [item for item in items if item.arrival_day is None]
    assert len(seeded) % batch_size == 0, (
        "the seeded layout must be a whole multiple of the batch size so "
        "the cursor windows stay aligned"
    )
    for winner, loser in duplicate_pairs:
        assert winner in by_id and loser in by_id
        win_prefix = int(by_id[winner].id[1:4])
        lose_prefix = int(by_id[loser].id[1:4])
        assert win_prefix // batch_size == lose_prefix // batch_size, (
            f"duplicate pair {winner!r}/{loser!r} straddles a window boundary"
        )
    for earlier, later in contradiction_pairs:
        assert earlier in by_id and later in by_id
        ear_prefix = int(by_id[earlier].id[1:4])
        lat_prefix = int(by_id[later].id[1:4])
        assert ear_prefix // batch_size == lat_prefix // batch_size, (
            f"contradiction pair {earlier!r}/{later!r} straddles a window boundary"
        )
    for item in items:
        if item.arrival_day is not None:
            prefix = int(item.id[1:4])
            assert prefix >= len(seeded), "arrivals must occupy tail prefixes"

    roles = {item.role for item in items}
    valid_ids = tuple(
        sorted(
            item.id for item in items
            if item.role
            in ("anchor", "filler", "dup_winner", "contra_later", "arrival")
        )
    )
    return Scenario(
        mode=mode,
        horizon_days=horizon,
        batch_size=batch_size,
        items=tuple(items),
        duplicate_pairs=duplicate_pairs,
        contradiction_pairs=contradiction_pairs,
        anchor_ids=anchor_ids,
        stale_ids=stale_ids,
        revive_id=revive_id,
        valid_ids=valid_ids,
        arrivals=arrivals,
    )


# --- the instrument --------------------------------------------------------------------


def _quarantine_keys(state_dir: Path) -> set:
    """The keys currently held in the Gaia quarantine, read from its artifacts.

    A read-only inspection of the shipped quarantine directory (one JSON
    record per key); no Gaia operation is re-implemented here.
    """
    keys = set()
    quarantine_dir = state_dir / "quarantine"
    if not quarantine_dir.is_dir():
        return keys
    for path in sorted(quarantine_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("key"), str):
            keys.add(payload["key"])
    return keys


def run_instrument(mode: str = "full") -> Dict[str, Any]:
    """One full instrument run over a fresh temp state; returns the summary.

    Every artifact (the store, the Gaia state dir) lives under a system temp
    directory the run cleans up itself; nothing touches the real Gaia state
    dir or the real store.
    """
    scenario = build_scenario(mode)
    tmp = Path(tempfile.mkdtemp(prefix="gaia-eval-"))
    clock = DayClock()
    try:
        store = LocalStore(tmp / "store.sqlite3", clock=clock)
        config = GaiaConfig(
            state_dir=str(tmp / "gaia-state"),
            store_path=str(tmp / "store.sqlite3"),
            batch_size=scenario.batch_size,
            max_state_bytes=STATE_BUDGET_BYTES,
        )
        gaia = Gaia(store, config=config, clock=clock)

        # Seed the store with the scenario's initial memories.
        seeded = [item for item in scenario.items if item.arrival_day is None]
        store.write(
            [
                Observation(
                    id=item.id,
                    title=item.title,
                    content=item.content,
                    source="gaia-eval-seed",
                    tags=(),
                    valid_from=_iso(item.valid_from),
                    salience=item.salience,
                )
                for item in seeded
            ]
        )

        revive_day = {"quick": 5, "full": 12}[mode]
        superseded_keys: set = set()
        contradiction_pairs_seen: set = set()
        quarantine_reasons: Dict[str, str] = {}
        restored_keys: List[str] = []
        seconds_per_cycle: List[float] = []
        cycles: List[Dict[str, Any]] = []
        revive_back_in_store = False
        revive_valid_from_fresh = False

        for day in range(1, scenario.horizon_days + 1):
            # Memories flow in: the day's arrivals land before the cycle.
            arrivals_today = [
                item for item in scenario.items
                if item.arrival_day == day
            ]
            for item in arrivals_today:
                store.write(
                    [
                        Observation(
                            id=item.id,
                            title=item.title,
                            content=item.content,
                            source="gaia-eval-arrival",
                            tags=(),
                            valid_from=_iso(clock.now),
                            salience=item.salience,
                        )
                    ]
                )

            # The scheduled revive: the fact came back into use. Restore it
            # from the quarantine through the shipped restore, then re-evidence
            # it with a fresh instant so the caretaker sees current evidence.
            if day == revive_day:
                restore_report = gaia.restore([scenario.revive_id])
                restored_keys.extend(restore_report.get("restored", []))
                if scenario.revive_id in restore_report.get("unknown", []):
                    raise RuntimeError(
                        f"gaia_eval: revive {scenario.revive_id!r} was not in "
                        "the quarantine at its revive day; the scenario's "
                        "ground truth broke"
                    )
                stored = store.read(scenario.revive_id)
                if stored:
                    revived = dataclass_replace(
                        stored[0], valid_from=_iso(clock.now), salience=0.6
                    )
                    store.write([revived])
                    revive_back_in_store = True
                    revive_valid_from_fresh = (
                        store.read(scenario.revive_id)[0].valid_from
                        == _iso(clock.now)
                    )

            # One bounded incremental cycle through the shipped operations.
            started = time.perf_counter()
            report = gaia.run()
            seconds_per_cycle.append(time.perf_counter() - started)

            ops = report["ops"]
            review = ops["review"]
            cure = ops["cure"]
            purge = ops["purge"]
            for entry in review["contradictions"]:
                if entry["verdict"] in INVALIDATING:
                    contradiction_pairs_seen.add(
                        (entry["earlier"], entry["later"], entry["verdict"])
                    )
            for action in cure["actions"]:
                if (
                    action.get("kind") == "supersede-duplicate"
                    and action.get("outcome") == "applied"
                ):
                    superseded_keys.add(action["key"])
            for row in purge["quarantined"]:
                if row.get("outcome") == "applied":
                    quarantine_reasons.setdefault(row["key"], row["reason"])

            cycles.append(
                {
                    "day": day,
                    "clock": _iso(clock.now),
                    "run_id": report["run_id"],
                    "window_from": report["window"]["from"],
                    "window_to": report["window"]["to"],
                    "window_count": report["window"]["count"],
                    "exhausted": report["window"]["exhausted"],
                    "arrivals": len(arrivals_today),
                    "actions": report["actions"],
                    "cure_superseded": sum(
                        1 for a in cure["actions"]
                        if a.get("kind") == "supersede-duplicate"
                        and a.get("outcome") == "applied"
                    ),
                    "contradictions_reported": review["counts"]["contradictions"],
                    "reorder_applied": ops["reorder"]["applied"],
                    "quarantined": purge["counts"]["quarantined"],
                    "store_rows": report["store_rows"],
                    "seconds": seconds_per_cycle[-1],
                }
            )
            clock.advance()

        # --- the final readouts, through the shipped surfaces ---------------
        status = gaia.status()
        final_rows = store.observations()
        final_by_id = {obs.id: obs for obs in final_rows}
        quarantined_now = _quarantine_keys(tmp / "gaia-state")
        invalidation_entries = contradiction.load_invalidations(
            gaia.invalidations_file
        )
        invalidated_ids = {
            entry.get("id") for entry in invalidation_entries
            if isinstance(entry.get("id"), str)
        }

        lost_anchors: List[str] = []
        for anchor in scenario.anchor_ids:
            obs = final_by_id.get(anchor)
            if (
                obs is None
                or memory_placement.ARCHIVED_TAG in obs.tags
                or anchor in quarantined_now
                or anchor in invalidated_ids
            ):
                lost_anchors.append(anchor)

        mutated = superseded_keys | set(quarantine_reasons)
        false_positives = sorted(
            key for key in mutated if key in set(scenario.valid_ids)
        )
        obsolete_retired = sorted(
            key for key, reason in quarantine_reasons.items()
            if reason == "retention-low"
        )
        reason_counts: Dict[str, int] = {}
        for reason in quarantine_reasons.values():
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

        footprint = status["footprint"]
        store_bytes = (
            (tmp / "store.sqlite3").stat().st_size
            if (tmp / "store.sqlite3").is_file() else 0
        )

        return {
            "instrument": "bench/gaia_eval.py",
            "spec": "odd/tasks/audit-v020.md — S2 (T2): Gaia validation instrument",
            "version": 1,
            "mode": mode,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "operations_exercised": [
                "run (review -> cure -> reorder -> purge; bounded batches, "
                "durable cursor, isolated temp state dir)",
                "restore (quarantine records back into the store)",
            ],
            "scenario": {
                "seed": SCENARIO_SEED,
                "horizon_days": scenario.horizon_days,
                "batch_size": scenario.batch_size,
                "max_actions_per_run": config.max_actions_per_run,
                "seeded_items": len(seeded),
                "arrivals": len(scenario.items) - len(seeded),
                "arrival_days": list(scenario.arrivals),
                "revive_day": revive_day,
                "anchor_ids": list(scenario.anchor_ids),
                "stale_ids": list(scenario.stale_ids),
                "duplicate_pairs": [list(pair) for pair in scenario.duplicate_pairs],
                "contradiction_pairs": [
                    list(pair) for pair in scenario.contradiction_pairs
                ],
                "revive_id": scenario.revive_id,
            },
            "metrics": {
                "duplicates_removed": len(superseded_keys),
                "contradictions_detected": len(contradiction_pairs_seen),
                "obsolete_retired": len(obsolete_retired),
                "obsolete_retired_ids": obsolete_retired,
                "quarantine_reason_counts": reason_counts,
                "false_positives": {
                    "count": len(false_positives),
                    "items": false_positives,
                    "definition": (
                        "scenario-valid items (critical anchors, valid "
                        "fillers, duplicate winners, contradiction later "
                        "facts, arrivals) that Gaia mutated: superseded by "
                        "cure or quarantined by purge. Read-only findings "
                        "(metadata gaps, retention flags) are not mutations "
                        "and never count."
                    ),
                },
                "restores_needed": len(restored_keys),
                "restored_ids": sorted(restored_keys),
                "important_info_lost": {
                    "count": len(lost_anchors),
                    "items": sorted(lost_anchors),
                    "definition": (
                        "critical anchors absent from the final store, "
                        "archived-tagged, present in the quarantine, or "
                        "invalidated in the shipped sidecar. Must be 0."
                    ),
                },
            },
            "consolidation": {
                "cycles": len(cycles),
                "days_simulated": scenario.horizon_days,
                "seconds_per_cycle": [round(s, 6) for s in seconds_per_cycle],
                "total_seconds": round(sum(seconds_per_cycle), 6),
                "mean_cycle_seconds": (
                    round(sum(seconds_per_cycle) / len(seconds_per_cycle), 6)
                    if seconds_per_cycle else 0.0
                ),
                "note": (
                    "wall-clock measurements of simulated cycles on the host "
                    "running the instrument; volatile, not scenario outputs"
                ),
            },
            "footprint": {
                "bytes_used": footprint["total_bytes"],
                "budget_bytes": config.max_state_bytes,
                "within_budget": footprint["total_bytes"] <= config.max_state_bytes,
                "by_area": footprint["by_area"],
                "store_bytes": store_bytes,
            },
            "final": {
                "store_rows": len(final_rows),
                "store_ids": sorted(final_by_id),
                "quarantine_records": len(quarantined_now),
                "revive_back_in_store": revive_back_in_store,
                "revive_valid_from_fresh": revive_valid_from_fresh,
            },
            "cycles": cycles,
            "limits": [
                "Own seeded scenario only: these numbers describe this "
                "instrument over handcrafted memories, not production use.",
                "No production claim: the real 30-day run on real memories "
                "from the audit proposal stays an explicit open item and is "
                "never claimed here.",
                "No quality claim beyond the measured numbers: the metrics "
                "are observations of this scenario's ground truth under the "
                "shipped Gaia operations.",
                "Consolidation times are host measurements of simulated "
                "cycles, not production load measurements.",
                "Gaia ran with the deterministic planner; no model hook was "
                "injected.",
            ],
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --- the console entry ------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Gaia validation instrument (odd/tasks/audit-v020.md S2): an own "
            "seeded scenario over a 30-day simulated horizon (or --quick for "
            "a small-horizon test run), measured through the shipped Gaia "
            "operations."
        )
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="small-horizon mode (8 simulated days) for tests",
    )
    parser.add_argument(
        "--json-out",
        metavar="PATH",
        help="write the JSON summary to PATH (default: JSON on stdout)",
    )
    args = parser.parse_args(argv)
    mode = "quick" if args.quick else "full"
    report = run_instrument(mode)
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.json_out:
        target = Path(args.json_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        metrics = report["metrics"]
        footprint = report["footprint"]
        print(
            f"wrote {target}: duplicates_removed={metrics['duplicates_removed']} "
            f"contradictions_detected={metrics['contradictions_detected']} "
            f"obsolete_retired={metrics['obsolete_retired']} "
            f"false_positives={metrics['false_positives']['count']} "
            f"restores_needed={metrics['restores_needed']} "
            f"important_info_lost={metrics['important_info_lost']['count']} "
            f"footprint={footprint['bytes_used']}/{footprint['budget_bytes']} "
            f"within_budget={footprint['within_budget']}"
        )
    else:
        sys.stdout.write(text)
    return (
        0 if report["metrics"]["important_info_lost"]["count"] == 0 else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())