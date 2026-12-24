"""#192: a fila (`flag_people`) tem prazo quando o arquivo terminal está ligado.

`score` decai, mas nunca chega a zero, e `build_queue` listava toda pessoa com
N2 ou N3 até o fim da sessão. Com arquivo, a pessoa fora de quadro cuja flag
mais recente passou de `queue_max_age_s` sai da fila e do `person_level`. O
item sai inteiro ou fica inteiro, e quem está em cena não sai.
"""

import argparse
import math

import pytest

from custody_watch.alerts import DEFAULT_QUEUE_MAX_AGE_S
from custody_watch.comandos import serve
from custody_watch.config import Config, FlagConfig
from custody_watch.flags import TAU_S, WEIGHT_N1, WEIGHT_N3, FlagStore
from custody_watch.orchestrator import LiveSession
from custody_watch.scenario_model import identity_plane
from custody_watch.terminal_bag_archive import TerminalBagArchive
from custody_watch.tracking import TrackedDetection
from custody_watch.types import Flag, FlagLevel
from tests.sessoes_192 import CICLOS, plano_sintetico, roda, sintetico

IDADE_S = 100.0


def _flag(pessoa, t, nivel=FlagLevel.N2, bag=1):
    return Flag("teste", nivel, pessoa, bag, t, 1.0, f"p{pessoa} em {t}")


# --- a regra, no FlagStore ---------------------------------------------------


def test_sai_so_quem_esta_ausente_e_tem_a_ultima_flag_antiga():
    store = FlagStore()
    store.add(_flag(1, 0.0))
    store.add(_flag(2, 0.0))
    store.add(_flag(2, 50.0))  # a flag nova segura o item inteiro
    store.add(_flag(3, 0.0))  # em cena
    assert store.expire(50.0, presentes={3}) == [1]
    assert store.people() == [2, 3]
    assert [f.t for f in store.for_person(2)] == [0.0, 50.0]


def test_drop_da_ultima_flag_nao_deixa_chave_vazia():
    store = FlagStore()
    store.add(_flag(1, 0.0, bag=1))
    store.add(_flag(1, 1.0, bag=2))
    assert store.drop(1, 1) == 1
    assert store.people() == [1]
    assert store.drop(1, 2) == 1
    assert store.people() == []
    assert store.drop(1, 2) == 0


def test_default_deixa_um_n3_pesando_menos_que_um_n1_novo():
    assert WEIGHT_N3 * math.exp(-DEFAULT_QUEUE_MAX_AGE_S / TAU_S) < WEIGHT_N1


# --- a sessão ----------------------------------------------------------------


def test_sem_arquivo_a_fila_guarda_a_sessao_inteira():
    assert len(roda(sintetico(), plano_sintetico()).queue()) >= CICLOS - 1


def test_com_arquivo_a_fila_tem_teto_e_o_que_fica_e_igual(tmp_path):
    base = roda(sintetico(), plano_sintetico())
    sessao = roda(
        sintetico(),
        plano_sintetico(),
        TerminalBagArchive(tmp_path / "t.sqlite"),
        alias_idle_s=5.0,
        queue_max_age_s=IDADE_S,
    )
    corte = sessao.t - IDADE_S
    recentes = {
        p for p in base._s.flags.people() if max(f.t for f in base._s.flags.for_person(p)) >= corte
    }
    assert recentes
    assert sessao.queue() == [item for item in base.queue() if item.person in recentes]
    # Uma pessoa por ciclo de 20 s.
    assert len(sessao._s.flags.people()) <= IDADE_S / 20.0 + 1
    # O prazo é da fila: nenhum evento muda.
    assert [e.to_dict() for e in sessao.events] == [e.to_dict() for e in base.events]
    antiga = next(p for p in base._s.flags.people() if p not in recentes)
    assert base.person_level(antiga) is not None
    assert sessao.person_level(antiga) is None


DONO, ESTRANHO, MALA = 1, 2, 3


def _caixa(track, cls, x):
    return TrackedDetection(track, cls, (x - 0.2, 0.0, x + 0.2, 100.0))


def _cena(archive, estranho_em_cena, fim=200.0, config=None, **kwargs):
    """O dono deposita em x=0 e fica; o estranho encosta quando a função diz."""
    sessao = LiveSession(identity_plane(), config or Config(), terminal_archive=archive, **kwargs)
    for quadro in range(int(fim * 5) + 1):
        t = quadro / 5
        tracked = [_caixa(DONO, "person", 0.3), _caixa(MALA, "suitcase", 0.0)]
        if estranho_em_cena(t):
            tracked.append(_caixa(ESTRANHO, "person", -0.5))
        sessao.feed(t, tracked)
    return sessao


def test_quem_continua_em_cena_nao_sai_nem_e_sinalizado_de_novo(tmp_path):
    """Senão o tempo parado ao lado renovaria o peso: permanência vira suspeita."""
    sessao = _cena(
        TerminalBagArchive(tmp_path / "t.sqlite"),
        lambda t: t >= 10.0,
        alias_idle_s=5.0,
        queue_max_age_s=20.0,
    )
    flags = sessao._s.flags.for_person(ESTRANHO)
    assert [(f.level, f.t) for f in flags] == [(FlagLevel.N2, 10.0)]
    assert sessao.person_level(ESTRANHO) is FlagLevel.N2


def test_quem_volta_e_encosta_de_novo_depois_do_prazo_volta_a_fila(tmp_path):
    """A marca de "já sinalizado" sai com a flag. Se ficasse, o segundo contato
    com a mesma bagagem aberta seria mudo: sem flag antiga e sem flag nova."""
    sessao = _cena(
        TerminalBagArchive(tmp_path / "t.sqlite"),
        lambda t: 10.0 <= t < 12.0 or t >= 150.0,
        alias_idle_s=5.0,
        queue_max_age_s=20.0,
    )
    flags = sessao._s.flags.for_person(ESTRANHO)
    assert [(f.level, f.t) for f in flags] == [(FlagLevel.N2, 150.0)]


@pytest.mark.parametrize(
    ("fim", "prazo", "na_fila"),
    [
        (245.0, None, True),
        (255.0, None, False),  # 4 x 60 s depois da flag em t=10
        (255.0, 600.0, True),  # o prazo pedido vence o derivado
    ],
)
def test_prazo_default_acompanha_o_tau_da_config(tmp_path, fim, prazo, na_fila):
    sessao = _cena(
        TerminalBagArchive(tmp_path / "t.sqlite"),
        lambda t: 10.0 <= t < 12.0,
        fim=fim,
        config=Config(flags=FlagConfig(tau_s=60.0)),
        alias_idle_s=5.0,
        queue_max_age_s=prazo,
    )
    assert [item.person for item in sessao.queue()] == ([ESTRANHO] if na_fila else [])


# --- configuração ------------------------------------------------------------


def test_prazo_exige_arquivo_e_valor_positivo(tmp_path):
    with pytest.raises(ValueError, match="arquivo terminal"):
        LiveSession(plano_sintetico(), queue_max_age_s=10.0)
    for invalido in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="positiv"):
            LiveSession(
                plano_sintetico(),
                terminal_archive=TerminalBagArchive(tmp_path / f"{invalido}.sqlite"),
                queue_max_age_s=invalido,
            )


@pytest.mark.parametrize("tau_s", [1e308, 10**308], ids=["float", "int"])
def test_prazo_derivado_que_estoura_e_recusado_como_o_explicito(tmp_path, tau_s):
    """`tau_s` finito passa pela config, mas quatro vezes ele não cabe em float.

    Com prazo infinito a fila nunca venceria, e em silêncio: justo o que ligar
    o arquivo terminal promete evitar.
    """
    config = Config(flags=FlagConfig(tau_s=tau_s))
    with pytest.raises(ValueError, match=r"prazo da fila deve ser positivo e finito.*tau_s"):
        LiveSession(
            plano_sintetico(),
            config,
            terminal_archive=TerminalBagArchive(tmp_path / "t.sqlite"),
        )


def test_tau_que_estoura_o_prazo_segue_valendo_onde_o_prazo_nao_sai_dele(tmp_path):
    """Sem arquivo não há prazo, e com prazo pedido o derivado não entra."""
    config = Config(flags=FlagConfig(tau_s=1e308))
    LiveSession(plano_sintetico(), config)
    sessao = LiveSession(
        plano_sintetico(),
        config,
        terminal_archive=TerminalBagArchive(tmp_path / "t.sqlite"),
        queue_max_age_s=600.0,
    )
    assert sessao._s.queue_max_age_s == 600.0


def test_flag_da_cli_exige_arquivo_e_chega_a_sessao(tmp_path, monkeypatch):
    base = ["serve.py", "0", "--journal-dir", "unused"]
    monkeypatch.setattr("sys.argv", base)
    assert serve._argumentos().queue_max_age_s is None
    for invalida in (
        ["--queue-max-age-s", "5"],
        ["--archive-terminal-bags", "--queue-max-age-s", "0"],
    ):
        monkeypatch.setattr("sys.argv", base + invalida)
        with pytest.raises(SystemExit) as caught:
            serve._argumentos()
        assert caught.value.code == 2
    monkeypatch.setattr("sys.argv", [*base, "--archive-terminal-bags", "--queue-max-age-s", "7.5"])
    assert serve._argumentos().queue_max_age_s == 7.5

    for idade, efetiva in ((None, DEFAULT_QUEUE_MAX_AGE_S), (7.5, 7.5)):
        args = argparse.Namespace(
            journal_dir=tmp_path / str(idade),
            journal_part_records=10,
            journal_fsync=False,
            event_tail=8,
            archive_terminal_bags=True,
            reconnect_attempts=0,
            queue_max_age_s=idade,
        )
        sessao, writer = serve._session(args, plano_sintetico(), Config())
        try:
            assert sessao._s.queue_max_age_s == efetiva
        finally:
            writer.close()
