"""#192: grupos ociosos saem da RAM para o arquivo e voltam com o membro.

Cada pessoa que deposita uma bagagem ganha um grupo, e o grupo fica na RAM a
sessão inteira (`groups`, `group_members`, `party_membership`). Com o arquivo
terminal opt-in, grupo que não é dono de custódia aberta e cujos membros estão
todos fora de quadro há mais que `alias_idle_s` vai para o mesmo SQLite; volta
à RAM, com o mesmo id e os mesmos vínculos, quando um membro reaparece ou
quando alguém pede o grupo dele. Sem arquivo nada muda.
"""

import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from custody_watch.config import Config
from custody_watch.events import EventLog
from custody_watch.orchestrator import LiveSession
from custody_watch.scenario_model import identity_plane
from custody_watch.scenarios import build_scenarios
from custody_watch.terminal_bag_archive import TerminalBagArchive
from custody_watch.types import Bond, Party

sys.path.insert(0, str(Path(__file__).parent))
from test_estado_encerrado import (  # noqa: E402
    CICLOS,
    _cenas_encadeadas,
    _observavel,
    _plano_sintetico,
    _roda,
    _sintetico,
)


def _pessoas_que_voltam(fps=10.0, folga_s=40.0, voltas=2):
    """Os cenários repetidos com os MESMOS ids de pessoa e bagagens novas: cada
    dono, acompanhante e estranho volta à cena depois de ficar ocioso."""
    inicio, volta_bag = 0.0, 0
    for _ in range(voltas):
        for cena in build_scenarios():
            ultimo = inicio
            for t, tracked in cena.frames(fps):
                ultimo = round(inicio + t, 9)
                yield (
                    ultimo,
                    [
                        d if d.cls == "person" else replace(d, track_id=d.track_id + volta_bag)
                        for d in tracked
                    ],
                )
            inicio, volta_bag = round(ultimo + folga_s, 9), volta_bag + 1000


def _grupos(sessao):
    """Todo grupo formado na sessão, da RAM ou do arquivo."""
    s = sessao._s
    grupos = {}
    for party_id in range(1, s.parties._next_id):
        party = s.parties.get(party_id)
        if party is None and s.registry.archiving:
            with sqlite3.connect(s.registry._archive.path) as conexao:
                row = conexao.execute(
                    "SELECT track_id FROM idle_party_members WHERE party_id=?", (str(party_id),)
                ).fetchone()
            party = s.registry.archive_call("idle_party_of", int(row[0]))
        grupos[party_id] = party
    return grupos


def test_sem_arquivo_grupos_crescem_como_antes():
    s = _roda(_sintetico(), _plano_sintetico())._s
    assert len(s.parties._parties) >= CICLOS - 2
    assert s.pessoas_vistas == {}


def test_com_arquivo_grupos_tem_teto(tmp_path):
    sessao = _roda(_sintetico(), _plano_sintetico(), tmp_path)
    s = sessao._s
    donos = {b.owner_party for b in s.registry.unresolved()}
    # Na RAM: só grupo dono de custódia aberta ou com alguém visto na janela.
    for party_id, party in s.parties._parties.items():
        assert party_id in donos or any(m in s.pessoas_vistas for m in party.members)
    assert len(s.parties._parties) <= len(donos) + len(s.pessoas_vistas)
    assert len(s.parties._party_of) == sum(len(p.members) for p in s.parties._parties.values())
    assert all(visto >= s.t - s.registry.idle_s for visto in s.pessoas_vistas.values())
    # O resto está no arquivo, e nenhum grupo some.
    grupos = _grupos(sessao)
    assert all(party is not None for party in grupos.values())
    assert len(grupos) > len(s.parties._parties)


@pytest.mark.parametrize("cena", ["sintetico", "cenarios", "pessoas_que_voltam"])
def test_com_arquivo_eventos_grupos_e_identidades_identicos(tmp_path, cena):
    quadros, plano = {
        "sintetico": lambda: (list(_sintetico(100 * 30)), _plano_sintetico()),
        "cenarios": lambda: (list(_cenas_encadeadas()), identity_plane()),
        "pessoas_que_voltam": lambda: (list(_pessoas_que_voltam()), identity_plane()),
    }[cena]()
    base = _roda(quadros, plano)
    arquivada = _roda(quadros, plano, tmp_path, alias_idle_s=5.0)

    assert _observavel(arquivada) == _observavel(base)
    # Mesmos grupos, ids, membros e vínculos, estejam na RAM ou no disco.
    assert _grupos(arquivada) == _grupos(base)
    assert arquivada._s.parties._next_id == base._s.parties._next_id
    # E grupos saíram de fato: o teste não passa por omissão.
    assert len(arquivada._s.parties._parties) < len(base._s.parties._parties)


def test_membro_que_volta_traz_o_grupo_e_dono_nao_ganha_grupo_novo(tmp_path, monkeypatch):
    """Exercita a volta: sem restaurar, o dono que reaparece formaria um grupo
    novo (PARTY_FORMED a mais) e a posse da bagagem nova iria para ele."""
    quadros = list(_pessoas_que_voltam())
    base = _roda(quadros, identity_plane())
    restaurados = []
    original = TerminalBagArchive.idle_party_of

    def espia(self, track_id):
        grupo = original(self, track_id)
        if grupo is not None:
            restaurados.append(grupo.party_id)
        return grupo

    monkeypatch.setattr(TerminalBagArchive, "idle_party_of", espia)
    arquivada = _roda(quadros, identity_plane(), tmp_path, alias_idle_s=5.0)

    assert restaurados, "nenhum membro voltou para um grupo guardado"
    assert [e.to_dict() for e in arquivada.events] == [e.to_dict() for e in base.events]
    with sqlite3.connect(arquivada._s.registry._archive.path) as conexao:
        guardados = conexao.execute("SELECT COUNT(*) FROM idle_parties").fetchone()[0]
    assert guardados + len(arquivada._s.parties._parties) == arquivada._s.parties._next_id - 1


def test_party_of_publico_le_o_grupo_guardado(tmp_path):
    base = _roda(_sintetico(), _plano_sintetico())
    arquivada = _roda(_sintetico(), _plano_sintetico(), tmp_path)
    pessoas = sorted(base._s.linker._windows)
    assert [arquivada.party_of(p) for p in pessoas] == [base.party_of(p) for p in pessoas]
    # Ler não traz de volta para a RAM.
    fora = [p for p in pessoas if p not in arquivada._s.parties._party_of]
    assert fora
    assert all(p not in arquivada._s.parties._party_of for p in fora)


def test_arquivo_guarda_e_devolve_grupo_igual(tmp_path):
    archive = TerminalBagArchive(tmp_path / "t.sqlite")
    grupo = Party(party_id=7, members={3: Bond.STRONG, 9: Bond.WEAK, 4: Bond.STRONG})
    archive.spill_parties([grupo])
    assert archive.idle_party_of(9) == grupo
    assert list(archive.idle_party_of(4).members) == [3, 9, 4]
    assert archive.idle_party_of(5) is None
    archive.unspill_party(7)
    assert archive.idle_party_of(3) is None
    with pytest.raises(ValueError, match="ausente"):
        archive.unspill_party(7)


def test_falha_ao_guardar_grupo_preserva_ram_e_bloqueia_a_sessao(tmp_path, monkeypatch):
    archive = TerminalBagArchive(tmp_path / "t.sqlite")

    def falha(*_args):
        raise OSError("falha de disco simulada")

    quadros = list(_sintetico(100 * 8))
    with monkeypatch.context() as patch:
        patch.setattr(archive, "spill_parties", falha)
        sessao = LiveSession(
            _plano_sintetico(),
            Config(),
            events=EventLog(max_events=10_000),
            terminal_archive=archive,
            alias_idle_s=5.0,
        )
        with pytest.raises(OSError, match="falha de disco"):
            for t, tracked in quadros:
                sessao.feed(t, tracked)
    antes = dict(sessao._s.parties._parties)
    assert antes, "o grupo que falhou ao sair continua na RAM"
    assert sessao._s.registry.archive_failed
    with pytest.raises(OSError, match="arquivo terminal falhou"):
        sessao.feed(sessao.t + 1.0, [])
    assert sessao._s.parties._parties == antes
