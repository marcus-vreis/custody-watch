"""Snapshots terminais locais; arquivo novo por registro, sem restaurar custódia.

Também guarda aliases ociosos de custódias ainda abertas (#30): saem da RAM do
registro, continuam resolvendo a mesma bagagem e viram tombstone junto com ela.
E grupos ociosos (#192), que voltam à RAM quando um membro reaparece, e a
última observação do portão e a janela de re-ID sem aparência de track ocioso.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from .json_entrada import carrega_json
from .types import TERMINAL_BAG_STATES, Bag, BagState, Bond, Observation, Party, Point

if TYPE_CHECKING:
    from .reid import TrackWindow

SCHEMA_VERSION = 5
"""1: snapshots e tombstones; 2: aliases ociosos (#30); 3: grupos ociosos (#192);
4: última observação de track ocioso no portão de plausibilidade (#192);
5: janela de re-ID sem amostra de aparência de track ocioso (#192)."""

_ORIGEM = "arquivo terminal"


class TerminalArchiveUnavailable(OSError):
    """Falha de inicialização, comunicável sem expor caminho/erro bruto."""


class TerminalBagArchive:
    """Arquivo opt-in; confirma bagagem e aliases antes de liberar os objetos.

    Conexões são fechadas em cada operação. Não mantém cache Python de registros;
    consultas completas são explícitas e não pertencem ao caminho por frame.
    O arquivo cresce no disco; não substitui o journal nem limita outras coleções.

    `aliases` são tombstones: apontam só para bagagem terminal e nunca trocam de
    alvo. `idle_aliases` são aliases ociosos de bagagem ainda residente; o
    registro os apaga ao religar o track e `persist` os move para `aliases` na
    mesma transação que encerra a bagagem.

    `idle_parties` são grupos (#192) sem bagagem aberta e com todos os membros
    fora de quadro além da janela de ociosidade: id do grupo, ids dos membros e
    força do vínculo. Voltam para a RAM, e saem daqui, quando um membro reaparece.

    `idle_gate` guarda a última observação aceita (classe, posição no chão e
    instante) de track sem uso além da mesma janela; volta ao portão de
    plausibilidade na próxima observação daquele track.

    `idle_reid` guarda, de track sem uso além da mesma janela e **sem amostra
    de aparência**, a janela do religador: instantes de início e fim, última
    posição no chão e ordem de criação. Assinatura de aparência nunca entra
    aqui: `spill_reid_windows` recusa janela com amostra (PRIVACY.md).
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).resolve()
        self._lock = threading.Lock()
        self._claimed = False
        self._namespace = uuid4().hex
        with self.path.open("xb"):
            pass
        with self._connection(initializing=True) as connection:
            connection.executescript(
                "CREATE TABLE bags (bag_id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
                "CREATE TABLE aliases (track_id TEXT PRIMARY KEY, bag_id TEXT NOT NULL "
                "REFERENCES bags(bag_id));"
                "CREATE TABLE idle_aliases (track_id TEXT PRIMARY KEY, bag_id TEXT NOT NULL);"
                "CREATE INDEX idle_aliases_bag ON idle_aliases(bag_id);"
                "CREATE TABLE idle_parties (party_id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
                "CREATE TABLE idle_party_members (track_id TEXT PRIMARY KEY, "
                "party_id TEXT NOT NULL REFERENCES idle_parties(party_id));"
                "CREATE INDEX idle_party_members_party ON idle_party_members(party_id);"
                "CREATE TABLE idle_gate (track_id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
                "CREATE TABLE idle_reid (track_id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
                "CREATE TABLE metadata (namespace TEXT NOT NULL);"
                f"PRAGMA user_version={SCHEMA_VERSION};"
            )
            connection.execute("INSERT INTO metadata VALUES (?)", (self._namespace,))

    @contextmanager
    def _connection(self, *, initializing: bool = False) -> Iterator[sqlite3.Connection]:
        # mode=rw impede recriar silenciosamente um arquivo removido/trocado.
        with (
            self._lock,
            closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as connection,
        ):
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA cache_size=-256")
            connection.execute("PRAGMA synchronous=FULL")
            if not initializing:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                namespaces = connection.execute("SELECT namespace FROM metadata").fetchall()
                if version != SCHEMA_VERSION or namespaces != [(self._namespace,)]:
                    raise ValueError("namespace ou versão do arquivo terminal incompatível")
            with connection:
                yield connection

    def claim(self) -> None:
        """Proíbe compartilhar tombstones entre registros/segmentos novos."""
        with self._connection() as connection:
            count = connection.execute("SELECT COUNT(*) FROM bags").fetchone()[0]
            if self._claimed or count:
                raise ValueError("arquivo já vinculado a outro registro")
            self._claimed = True

    def persist(self, bag: Bag, aliases: dict[int, int]) -> None:
        if bag.state not in TERMINAL_BAG_STATES:
            raise ValueError("somente bagagem terminal pode ser arquivada")
        if any(value != bag.bag_id for value in aliases.values()):
            raise ValueError("alias aponta para outra bagagem")
        payload = asdict(bag)
        payload["state"] = bag.state.name
        payload["occlusion_candidates"] = sorted(bag.occlusion_candidates)
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self._connection() as connection:
            connection.execute("INSERT INTO bags VALUES (?, ?)", (str(bag.bag_id), text))
            connection.executemany(
                "INSERT INTO aliases VALUES (?, ?)",
                [(str(track), str(target)) for track, target in aliases.items()],
            )
            connection.execute(
                "INSERT INTO aliases SELECT track_id, bag_id FROM idle_aliases WHERE bag_id=?",
                (str(bag.bag_id),),
            )
            connection.execute("DELETE FROM idle_aliases WHERE bag_id=?", (str(bag.bag_id),))

    def spill(self, aliases: dict[int, int]) -> None:
        """Guarda aliases ociosos de custódia aberta, numa transação só."""
        with self._connection() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO idle_aliases VALUES (?, ?)",
                [(str(track), str(target)) for track, target in aliases.items()],
            )

    def unspill(self, track_id: int) -> int:
        """Esquece o alias ocioso do track, que o registro vai religar; devolve 0 ou 1."""
        with self._connection() as connection:
            return connection.execute(
                "DELETE FROM idle_aliases WHERE track_id=?", (str(track_id),)
            ).rowcount

    def spill_parties(self, parties: list[Party]) -> None:
        """Guarda grupos ociosos (ids e vínculos, nada mais), numa transação só."""
        with self._connection() as connection:
            connection.executemany(
                "INSERT INTO idle_parties VALUES (?, ?)",
                [
                    (
                        str(party.party_id),
                        json.dumps(
                            {
                                "party_id": party.party_id,
                                "members": [[m, bond.value] for m, bond in party.members.items()],
                            }
                        ),
                    )
                    for party in parties
                ],
            )
            connection.executemany(
                "INSERT INTO idle_party_members VALUES (?, ?)",
                [(str(m), str(party.party_id)) for party in parties for m in party.members],
            )

    def idle_party_of(self, track_id: int) -> Party | None:
        """O grupo ocioso de que a pessoa é membro, se houver; só leitura."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT p.party_id, p.payload FROM idle_party_members m "
                "JOIN idle_parties p ON p.party_id = m.party_id WHERE m.track_id=?",
                (str(track_id),),
            ).fetchone()
        if row is None:
            return None
        payload = carrega_json(row[1], _ORIGEM)
        party = Party(
            party_id=int(payload["party_id"]),
            members={int(m): Bond(bond) for m, bond in payload["members"]},
        )
        if str(party.party_id) != row[0] or track_id not in party.members:
            raise ValueError("grupo ocioso inválido")
        return party

    def spill_observations(self, observations: list[Observation]) -> None:
        """Guarda a última observação de tracks ociosos do portão, numa transação."""
        with self._connection() as connection:
            connection.executemany(
                "INSERT INTO idle_gate VALUES (?, ?)",
                [
                    (
                        str(o.track_id),
                        json.dumps(
                            {"cls": o.cls, "x": o.position.x, "y": o.position.y, "t": o.t},
                            allow_nan=False,
                        ),
                    )
                    for o in observations
                ],
            )

    def idle_observation(self, track_id: int) -> Observation | None:
        """A observação guardada do track, se houver; só leitura."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload FROM idle_gate WHERE track_id=?", (str(track_id),)
            ).fetchone()
        if row is None:
            return None
        payload = carrega_json(row[0], _ORIGEM)
        return Observation(
            track_id, payload["cls"], Point(payload["x"], payload["y"]), payload["t"]
        )

    def unspill_observation(self, track_id: int) -> None:
        """Esquece a observação guardada, que voltou à RAM do portão."""
        with self._connection() as connection:
            if not connection.execute(
                "DELETE FROM idle_gate WHERE track_id=?", (str(track_id),)
            ).rowcount:
                raise ValueError("observação ociosa ausente do arquivo")

    def spill_reid_windows(self, windows: list[TrackWindow]) -> None:
        """Guarda janelas de re-ID ociosas sem amostra, numa transação só."""
        if any(w.samples for w in windows):
            raise ValueError("assinatura de aparência não vai para o arquivo")
        with self._connection() as connection:
            connection.executemany(
                "INSERT INTO idle_reid VALUES (?, ?)",
                [
                    (
                        str(w.track_id),
                        json.dumps(
                            {
                                "first_t": w.first_t,
                                "last_t": w.last_t,
                                "x": w.last_position.x,
                                "y": w.last_position.y,
                                "seq": w.seq,
                            },
                            allow_nan=False,
                        ),
                    )
                    for w in windows
                ],
            )

    def idle_reid_window(self, track_id: int) -> tuple[float, float, Point, int] | None:
        """(início, fim, última posição, ordem) da janela guardada; só leitura."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload FROM idle_reid WHERE track_id=?", (str(track_id),)
            ).fetchone()
        if row is None:
            return None
        payload = carrega_json(row[0], _ORIGEM)
        return (
            payload["first_t"],
            payload["last_t"],
            Point(payload["x"], payload["y"]),
            int(payload["seq"]),
        )

    def unspill_reid_window(self, track_id: int) -> None:
        """Esquece a janela guardada, que voltou à RAM do religador."""
        with self._connection() as connection:
            if not connection.execute(
                "DELETE FROM idle_reid WHERE track_id=?", (str(track_id),)
            ).rowcount:
                raise ValueError("janela ociosa ausente do arquivo")

    def unspill_party(self, party_id: int) -> None:
        """Esquece o grupo ocioso, que voltou à RAM."""
        with self._connection() as connection:
            connection.execute("DELETE FROM idle_party_members WHERE party_id=?", (str(party_id),))
            if not connection.execute(
                "DELETE FROM idle_parties WHERE party_id=?", (str(party_id),)
            ).rowcount:
                raise ValueError("grupo ocioso ausente do arquivo")

    @staticmethod
    def _decode(text: str, bag_id: int) -> Bag:
        payload = carrega_json(text, _ORIGEM)
        json.dumps(payload, allow_nan=False)
        payload["anchor"] = Point(**payload["anchor"])
        payload["state"] = BagState[payload["state"]]
        payload["occlusion_candidates"] = set(payload["occlusion_candidates"])
        bag = Bag(**payload)
        if bag.bag_id != bag_id or bag.state not in TERMINAL_BAG_STATES:
            raise ValueError("snapshot terminal inválido")
        return bag

    def get(self, bag_id: int) -> Bag | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload FROM bags WHERE bag_id=?", (str(bag_id),)
            ).fetchone()
        return None if row is None else self._decode(row[0], bag_id)

    def canonical(self, track_id: int) -> int:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT bag_id FROM aliases WHERE track_id=?", (str(track_id),)
            ).fetchone()
            if row is None:
                row = connection.execute(
                    "SELECT bag_id FROM idle_aliases WHERE track_id=?", (str(track_id),)
                ).fetchone()
        return track_id if row is None else int(row[0])

    def link(self, track_id: int, bag_id: int) -> None:
        with self._connection() as connection:
            previous = connection.execute(
                "SELECT bag_id FROM aliases WHERE track_id=?", (str(track_id),)
            ).fetchone()
            if previous is not None:
                if previous != (str(bag_id),):
                    raise ValueError("alias terminal não pode trocar de bagagem")
                return
            connection.execute("INSERT INTO aliases VALUES (?, ?)", (str(track_id), str(bag_id)))

    def links(self, track_ids: set[int] | None = None) -> dict[int, int]:
        with self._connection() as connection:
            if track_ids is None:
                rows = connection.execute(
                    "SELECT track_id, bag_id FROM idle_aliases "
                    "UNION ALL SELECT track_id, bag_id FROM aliases"
                ).fetchall()
            else:
                rows = []
                for track_id in track_ids:
                    rows.extend(
                        connection.execute(
                            "SELECT track_id, bag_id FROM idle_aliases WHERE track_id=?1 "
                            "UNION ALL SELECT track_id, bag_id FROM aliases WHERE track_id=?1",
                            (str(track_id),),
                        ).fetchall()
                    )
        return {int(track): int(bag) for track, bag in rows}

    def all(self) -> list[Bag]:
        """Consulta histórica completa; pode materializar todo o arquivo em RAM."""
        with self._connection() as connection:
            rows = connection.execute("SELECT bag_id, payload FROM bags ORDER BY rowid").fetchall()
        return [self._decode(text, int(bag_id)) for bag_id, text in rows]

    def counts(self) -> dict[str, int]:
        with self._connection() as connection:
            bags = connection.execute("SELECT COUNT(*) FROM bags").fetchone()[0]
            links = connection.execute(
                "SELECT (SELECT COUNT(*) FROM aliases) + (SELECT COUNT(*) FROM idle_aliases)"
            ).fetchone()[0]
        return {"bags": bags, "bag_links": links}
