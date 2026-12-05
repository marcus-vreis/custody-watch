"""#30: aliases de track ociosos saem da RAM só quando há arquivo persistido.

Uma bagagem parada que o detector perde por 0,4 s a cada 3 s ganha um track
novo a cada retorno, e cada um vira um alias em `_by_track`. Sem arquivo o mapa
cresce sem teto (comportamento preservado: não há de onde recuperar a
identidade). Com o arquivo terminal opt-in, alias ocioso além da janela vai para
o mesmo SQLite e continua resolvendo a mesma bagagem; alias em uso fica na RAM.
"""

import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from custody_watch.bag_registry import DEFAULT_ALIAS_IDLE_S, BagRegistry
from custody_watch.config import Config
from custody_watch.events import EventLog
from custody_watch.ground_plane import GroundPlane
from custody_watch.orchestrator import LiveSession
from custody_watch.terminal_bag_archive import TerminalBagArchive
from custody_watch.tracking import TrackedDetection
from custody_watch.types import BagState, Observation, Point

sys.path.insert(0, str(Path(__file__).parent))
from test_bagagem_piscando import CICLO_S, DURACAO_S, LACUNA_S, PASSO_S  # noqa: E402

TRACKS_DO_CENARIO = range(100, 100 + int(DURACAO_S / CICLO_S))


def _roda(archive: TerminalBagArchive | None = None, **kwargs) -> LiveSession:
    """O cenário do #157, com dono nos primeiros 20 s."""
    sessao = LiveSession(
        GroundPlane(np.diag([0.01, 0.01, 1.0])),
        Config(),
        events=EventLog(max_events=100_000),
        terminal_archive=archive,
        **kwargs,
    )
    for i in range(int(DURACAO_S / PASSO_S)):
        t = round(i * PASSO_S, 9)
        tracked = []
        if t < 20.0:
            tracked.append(TrackedDetection(1, "person", (160.0, 200.0, 240.0, 370.0)))
        if t % CICLO_S >= LACUNA_S:
            novo_id = 100 + int(t // CICLO_S)
            tracked.append(TrackedDetection(novo_id, "suitcase", (205.0, 315.0, 235.0, 370.0)))
        sessao.feed(t, tracked)
    return sessao


def _eventos(sessao: LiveSession) -> list[tuple]:
    return [
        (e.kind, e.t_start, e.t_end, e.subject, e.bag, e.party, repr(e.evidence))
        for e in sessao.events
    ]


def test_sem_arquivo_aliases_crescem_sem_teto_como_antes():
    """Sem persistência não há de onde recuperar a identidade: nada expira."""
    sessao = _roda()
    registro = sessao._s.registry

    assert len(registro.links()) == len(TRACKS_DO_CENARIO) - 1
    assert registro.retention_status().resident_links == len(TRACKS_DO_CENARIO) - 1
    assert registro.expire_idle_aliases(10**9) == 0
    assert registro.retention_status().resident_links == len(TRACKS_DO_CENARIO) - 1


def test_janela_sem_arquivo_e_erro_de_configuracao():
    with pytest.raises(ValueError, match="arquivo"):
        BagRegistry(alias_idle_s=10.0)


@pytest.mark.parametrize("janela", [0.0, -1.0, float("nan"), float("inf")])
def test_janela_invalida_e_recusada(tmp_path, janela):
    with pytest.raises(ValueError, match="janela"):
        BagRegistry(terminal_archive=TerminalBagArchive(tmp_path / "t.sqlite"), alias_idle_s=janela)


@pytest.mark.parametrize("janela", [None, 5.0])
def test_com_arquivo_aliases_residentes_tem_teto_e_identidade_nao_muda(tmp_path, janela):
    base = _roda()
    kwargs = {} if janela is None else {"alias_idle_s": janela}
    sessao = _roda(TerminalBagArchive(tmp_path / "terminal.sqlite"), **kwargs)
    registro = sessao._s.registry
    efetiva = DEFAULT_ALIAS_IDLE_S if janela is None else janela
    status = registro.retention_status()

    # Teto: no máximo os tracks vistos dentro da janela, mais o atual.
    assert status.resident_links <= efetiva / CICLO_S + 2
    assert status.resident_links + status.archived_links == len(TRACKS_DO_CENARIO) - 1
    assert registro.archived_counts()["bag_links"] == status.archived_links
    # Nenhum alias vivo sai: fica na RAM exatamente quem foi visto na janela.
    fim = sessao.t
    ultimo_visto = {
        track: round((track - 100) * CICLO_S + CICLO_S - PASSO_S, 9)
        for track in TRACKS_DO_CENARIO[1:]
    }
    assert set(registro._by_track) == {
        track for track, visto in ultimo_visto.items() if visto >= fim - efetiva
    }
    assert max(TRACKS_DO_CENARIO) in registro._by_track
    assert list(registro._alias_seen) == sorted(registro._by_track)
    # O resto do cenário do #157 continua igual.
    assert len(registro.resident()) == 1
    assert Counter(e.kind.name for e in sessao.events)["BAG_APPEARED"] == 1

    # Identidade: mesmos eventos, mesmo mapa de aliases e mesma bagagem por track.
    assert _eventos(sessao) == _eventos(base)
    assert registro.links() == base._s.registry.links()
    assert sessao.result().bag_links == base.result().bag_links
    unica = registro.resident()[0]
    for track in TRACKS_DO_CENARIO:
        assert sessao.bag_for_track(track) is unica
        assert base.bag_for_track(track).bag_id == unica.bag_id


def test_alias_vivo_fica_na_ram_e_ocioso_resolve_pelo_arquivo(tmp_path):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    registro = BagRegistry(terminal_archive=archive, alias_idle_s=10.0)
    bag = registro.observe(Observation(1, "suitcase", Point(0, 0), 0.0))
    registro.touch(1, 0.0)
    registro.link_track(2, 1)
    registro.touch(2, 1.0)
    registro.link_track(3, 1)
    registro.touch(3, 2.0)
    for t in range(3, 30):
        registro.touch(3, float(t))  # o track 3 segue visível

    # Dentro da janela ninguém sai.
    assert registro.expire_idle_aliases(11.0) == 0
    assert registro.links() == {2: 1, 3: 1}

    assert registro.expire_idle_aliases(29.0) == 1
    assert registro._by_track == {3: 1}
    assert registro.retention_status().resident_links == 1
    assert registro.retention_status().archived_links == 1
    assert registro.archived_counts() == {"bags": 0, "bag_links": 1}
    # A identidade antiga ainda é a mesma bagagem residente, vinda do arquivo.
    assert registro.get_by_track(2) is bag
    assert registro.links() == {2: 1, 3: 1}
    assert registro.links(track_ids={2}) == {2: 1}
    # Track que nunca foi alias segue respondendo por si mesmo.
    assert registro.get_by_track(1) is bag
    assert registro.get_by_track(999) is None
    # Ver o track ocioso de novo não o expira por engano nem duplica o alias.
    registro.touch(2, 29.0)
    assert registro.expire_idle_aliases(10**6) == 1  # só o 3, agora ocioso
    assert registro.links() == {2: 1, 3: 1}
    assert registro.archived_counts() == {"bags": 0, "bag_links": 2}


def test_alias_expirado_religado_a_outra_bagagem_nao_deixa_resto_no_arquivo(tmp_path):
    """Religar um track ocioso troca o alvo na RAM e apaga o antigo do disco;
    senão o alvo antigo voltaria quando uma das bagagens fosse arquivada."""
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    registro = BagRegistry(terminal_archive=archive, alias_idle_s=1.0)
    a = registro.observe(Observation(1, "suitcase", Point(0, 0), 0.0))
    b = registro.observe(Observation(5, "suitcase", Point(9, 9), 0.0))
    registro.link_track(2, 1)
    assert registro.expire_idle_aliases(5.0) == 1
    assert registro.get_by_track(2) is a

    registro.link_track(2, 5)
    assert registro.get_by_track(2) is b
    assert registro.links() == {2: 5}

    a.state = BagState.RETIRADA_DONO
    b.state = BagState.RETIRADA_ESTRANHO
    assert registro.archive_terminal_bags() == 2
    assert registro.links() == {2: 5}
    assert registro.get_by_track(2).bag_id == 5
    assert registro.archived_counts() == {"bags": 2, "bag_links": 1}


def test_alias_expirado_vira_tombstone_quando_a_bagagem_encerra(tmp_path):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    registro = BagRegistry(terminal_archive=archive, alias_idle_s=1.0)
    bag = registro.observe(Observation(1, "suitcase", Point(0, 0), 0.0))
    registro.observe(Observation(5, "suitcase", Point(9, 9), 0.0))
    registro.link_track(2, 1)
    registro.link_track(3, 1)
    registro.touch(3, 4.0)
    assert registro.expire_idle_aliases(4.5) == 1  # só o 2

    bag.state = BagState.RETIRADA_ESTRANHO
    assert registro.archive_terminal_bags() == 1

    assert registro._by_track == {}
    assert registro._alias_seen == {}
    assert registro.links() == {2: 1, 3: 1}
    assert registro.get_by_track(2).state is BagState.RETIRADA_ESTRANHO
    assert registro.archived_counts() == {"bags": 1, "bag_links": 2}
    # Tombstone: o alias que expirou também não pode mais trocar de bagagem.
    with pytest.raises(ValueError, match="terminal"):
        registro.link_track(2, 5)
    with pytest.raises(ValueError, match="terminal"):
        registro.link_track(3, 5)
    # Nenhum alias ocioso sobra fora da tabela de tombstones.
    with sqlite3.connect(archive.path) as conexao:
        assert conexao.execute("SELECT COUNT(*) FROM idle_aliases").fetchone() == (0,)
        assert conexao.execute("SELECT COUNT(*) FROM aliases").fetchone() == (2,)


def test_falha_ao_expirar_preserva_alias_na_ram(tmp_path, monkeypatch):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    registro = BagRegistry(terminal_archive=archive, alias_idle_s=1.0)
    bag = registro.observe(Observation(1, "suitcase", Point(0, 0), 0.0))
    registro.link_track(2, 1)

    def falha(*_args):
        raise OSError("falha de disco simulada")

    with monkeypatch.context() as patch:
        patch.setattr(archive, "spill", falha)
        with pytest.raises(OSError, match="falha de disco"):
            registro.expire_idle_aliases(5.0)
    assert registro.archive_failed
    assert registro._by_track == {2: 1}
    assert registro.get_by_track(2) is bag
    assert registro.retention_status().archived_links == 0
    assert registro.archived_counts() == {"bags": 0, "bag_links": 0}


def test_arquivo_registra_versao_nova_do_esquema(tmp_path):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    with sqlite3.connect(archive.path) as conexao:
        assert conexao.execute("PRAGMA user_version").fetchone() == (5,)


def test_alias_expirado_religado_a_bagagem_arquivada_nao_quebra_arquivamento_posterior(tmp_path):
    """O alias ocioso T -> A (aberta) religado a B (já arquivada) vira só tombstone
    de B; arquivar A depois não tenta gravar T de novo (conflito de chave)."""
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    registro = BagRegistry(terminal_archive=archive, alias_idle_s=1.0)
    a = registro.observe(Observation(1, "suitcase", Point(0, 0), 0.0))
    b = registro.observe(Observation(5, "suitcase", Point(9, 9), 0.0))
    registro.link_track(2, 1)
    assert registro.expire_idle_aliases(5.0) == 1
    b.state = BagState.RETIRADA_DONO
    assert registro.archive_terminal_bags() == 1

    registro.link_track(2, 5)
    assert registro.get_by_track(2).bag_id == 5
    assert registro.links() == {2: 5}
    assert registro.retention_status().archived_links == 1
    assert registro.archived_counts() == {"bags": 1, "bag_links": 1}

    a.state = BagState.RETIRADA_ESTRANHO
    assert registro.archive_terminal_bags() == 1
    assert not registro.archive_failed
    assert registro.links() == {2: 5}
    assert registro.archived_counts() == {"bags": 2, "bag_links": 1}


def test_religar_alias_expirado_na_ram_desconta_do_contador_de_arquivados(tmp_path):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    registro = BagRegistry(terminal_archive=archive, alias_idle_s=1.0)
    registro.observe(Observation(1, "suitcase", Point(0, 0), 0.0))
    registro.link_track(2, 1)
    assert registro.expire_idle_aliases(5.0) == 1
    assert registro.retention_status().archived_links == 1

    registro.link_track(2, 1)
    status = registro.retention_status()
    assert (status.resident_links, status.archived_links) == (1, 0)
    assert registro.archived_counts() == {"bags": 0, "bag_links": 0}
    assert registro.links() == {2: 1}
