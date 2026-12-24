"""#192: janelas do religador (`linker_windows`, `linker_aliases`).

`TrackLinker` guarda, por identidade, a janela de vida do track e as amostras
de aparência, e o mapa de track bruto para canônico, a sessão inteira. Com o
arquivo terminal opt-in, a janela **sem amostra** de track sem uso há mais que
`alias_idle_s` vai para o mesmo SQLite (id, instantes, última posição no chão
e ordem de criação) e volta na primeira observação daquele track. Janela sem
amostra não pontua em `_match` e só o próprio track aponta para ela, então a
religação não muda; sem a volta, o track que reaparece com aparência ficaria
pendente (fora de `people`) em vez de seguir com a identidade que tinha.

Janelas com amostra e pendentes guardam assinatura de aparência, que não vai
para o disco (PRIVACY.md): `expire` não as tira. Quem as tira, descartando a
assinatura, é `esquece_aparencia` (`test_aparencia_ociosa.py`).
"""

import json
import sqlite3

import pytest

from custody_watch.config import ReidConfig
from custody_watch.reid import SIGNATURE_SIZE, Appearance, TrackLinker, TrackWindow
from custody_watch.terminal_bag_archive import TerminalBagArchive
from custody_watch.types import Point
from tests.sessoes_192 import (
    CENAS,
    CICLOS,
    identidades,
    janelas_guardadas,
    observavel,
    plano_sintetico,
    roda,
    sintetico,
)

APARENCIA = Appearance((1.0,) + (0.0,) * (SIGNATURE_SIZE - 1))


def _chamada(archive):
    return lambda nome, *args: getattr(archive, nome)(*args)


def test_sem_arquivo_janelas_crescem_como_antes():
    s = roda(sintetico(), plano_sintetico())._s
    assert len(s.linker._windows) >= CICLOS
    assert len(s.linker._canonical) >= CICLOS
    assert s.linker._sem_amostra == {}


def test_com_arquivo_janelas_tem_teto(tmp_path):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    sessao = roda(sintetico(), plano_sintetico(), archive)
    s = sessao._s
    corte = s.t - s.registry.idle_s
    # Na RAM, janela sem amostra só se usada dentro da janela de ociosidade.
    assert all(w.last_t >= corte for w in s.linker._windows.values() if not w.samples)
    # Uma pessoa por ciclo de 20 s: só os ciclos dentro da janela ficam.
    assert len(s.linker._windows) <= s.registry.idle_s / 20.0 + 1
    assert set(s.linker._canonical) == set(s.linker._windows)
    guardadas = janelas_guardadas(sessao)
    assert len(guardadas) + len(s.linker._windows) >= CICLOS
    assert not guardadas & set(s.linker._windows)


def test_arquivo_guarda_so_instantes_e_posicao(tmp_path):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    roda(sintetico(), plano_sintetico(), archive)
    with sqlite3.connect(archive.path) as conexao:
        payloads = [p for (p,) in conexao.execute("SELECT payload FROM idle_reid")]
    assert payloads
    assert all(set(json.loads(p)) == {"first_t", "last_t", "x", "y", "seq"} for p in payloads)


@pytest.mark.parametrize("cena", CENAS)
def test_com_arquivo_eventos_e_identidades_identicos(sessoes_192, cena):
    base, arquivada = sessoes_192.base(cena), sessoes_192.arquivada(cena)

    # `observavel` inclui as identidades do religador e os links.
    assert observavel(arquivada) == observavel(base)
    assert identidades(arquivada) == set(base._s.linker._windows)
    assert len(arquivada._s.linker._windows) < len(base._s.linker._windows)
    # O que ficou na RAM é o mesmo estado da base, campo a campo.
    for track_id, janela in arquivada._s.linker._windows.items():
        assert janela == base._s.linker._windows[track_id]
    # Pendente sai quando a ociosidade vence; os que ficam são os da base, e só
    # falta quem já venceu.
    s = arquivada._s
    corte = s.t - s.registry.idle_s
    vivos = {
        p: nasceu
        for p, nasceu in base._s.linker._pending_since.items()
        if nasceu + s.config.reid.max_settle_s >= corte
    }
    assert s.linker._pending_since == vivos
    assert s.linker._pending == {p: base._s.linker._pending[p] for p in vivos}


def test_pessoas_que_voltam_trazem_a_janela_do_disco(sessoes_192):
    arquivada = sessoes_192.arquivada("pessoas_que_voltam")
    assert arquivada._s.registry._archive.janelas_restauradas > 0


def test_religador_isolado_guarda_e_devolve_a_mesma_janela(tmp_path):
    archive = TerminalBagArchive(tmp_path / "t.sqlite")
    linker = TrackLinker(ReidConfig(), archive_call=_chamada(archive))
    assert linker.observe(1, 0.1, Point(1.25, -3.5), None).canonical_id == 1
    assert linker.expire(0.1) == 0  # visto no corte não sai
    assert linker.expire(0.2) == 1
    assert linker._windows == {} and linker._canonical == {}
    assert archive.idle_reid_window(1) == (0.1, 0.1, Point(1.25, -3.5), 0)

    # Volta com aparência: segue com a identidade, sem passar por pendente.
    # Sem a janela guardada, o track ficaria `settled=False` por min_samples.
    resolucao = linker.observe(1, 9.0, Point(2.0, -3.5), APARENCIA)
    assert resolucao.canonical_id == 1 and resolucao.settled
    assert linker._windows[1] == TrackWindow(1, 0.1, 9.0, Point(2.0, -3.5), [APARENCIA], 0)
    assert linker._pending == {}
    assert archive.idle_reid_window(1) is None
    # Com amostra, `expire` não a tira mais da RAM.
    assert linker.expire(1000.0) == 0
    assert list(linker._windows) == [1]


def test_janela_com_amostra_nunca_vai_ao_arquivo(tmp_path):
    archive = TerminalBagArchive(tmp_path / "t.sqlite")
    linker = TrackLinker(ReidConfig(min_samples=1), archive_call=_chamada(archive))
    assert linker.observe(1, 0.0, Point(0.0, 0.0), APARENCIA).settled
    assert linker.expire(1000.0) == 0
    assert list(linker._windows) == [1]
    with pytest.raises(ValueError, match="assinatura"):
        archive.spill_reid_windows([linker._windows[1]])
    with sqlite3.connect(archive.path) as conexao:
        assert conexao.execute("SELECT COUNT(*) FROM idle_reid").fetchone() == (0,)


def _empate(linker, guardar):
    """Duas janelas com o mesmo perfil; o desempate segue a ordem de criação."""
    linker.observe(1, 0.0, Point(0.0, 0.0), None)  # janela 1, sem amostra
    linker.observe(2, 0.0, Point(0.0, 0.0), APARENCIA)  # janela 2, com amostra
    if guardar:
        assert linker.expire(5.0) == 1  # só a janela 1 sai
    linker.observe(1, 10.0, Point(0.0, 0.0), APARENCIA)  # volta e ganha amostra
    return linker.observe(3, 12.0, Point(0.0, 0.0), APARENCIA)


def test_janela_que_volta_mantem_a_ordem_de_desempate(tmp_path):
    """Com `min_margin` zero (fora da faixa segura, só com override), o empate
    exato religa à janela criada primeiro. A que voltou do arquivo entra no fim
    do dicionário; sem ordenar por criação, a religação iria para a outra."""
    config = ReidConfig(min_samples=1, min_margin=0.0, position_slack_m=100.0)
    base = _empate(TrackLinker(config), guardar=False)
    archive = TerminalBagArchive(tmp_path / "t.sqlite")
    arquivada = _empate(TrackLinker(config, archive_call=_chamada(archive)), guardar=True)
    assert base.canonical_id == 1
    assert arquivada == base


def test_falha_ao_guardar_preserva_ram(tmp_path, monkeypatch):
    archive = TerminalBagArchive(tmp_path / "t.sqlite")
    linker = TrackLinker(ReidConfig(), archive_call=_chamada(archive))
    linker.observe(7, 0.0, Point(0.0, 0.0), None)

    def falha(*_args):
        raise OSError("falha de disco simulada")

    monkeypatch.setattr(archive, "spill_reid_windows", falha)
    with pytest.raises(OSError, match="falha de disco"):
        linker.expire(10.0)
    assert list(linker._windows) == [7] and linker._canonical == {7: 7}
    assert list(linker._sem_amostra) == [7]
