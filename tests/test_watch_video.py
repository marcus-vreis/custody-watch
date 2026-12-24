"""`custody-watch watch`: entrada inválida sai como mensagem, igual ao `serve`."""

import pytest

from custody_watch import cli


def _watch(tmp_path, *opcoes):
    """O vídeo só precisa existir: a recusa vem antes de decodificar."""
    video = tmp_path / "cena.mp4"
    video.write_bytes(b"")
    return cli.main(["watch", str(video), *map(str, opcoes)])


@pytest.mark.parametrize(
    ("conteudo", "trecho"),
    [
        ('{"party": {"min_extent_m": 0.0}}', "party.min_extent_m = 0.0 está fora da faixa segura"),
        ('{"flags": {"weight_n1": NaN}}', "flags.weight_n1 deve ser não negativo e finito"),
        (
            '{"flags": {"tau_s": {"value": 1, "unsafe_override": 123}}}',
            "unsafe_override precisa ser texto",
        ),
        ('{"partyy": {}}', "seção desconhecida 'partyy'"),
        ("{", "line 1 column 2"),
    ],
    ids=[
        "fora-da-faixa",
        "nao-finito",
        "override-nao-texto",
        "secao-desconhecida",
        "json-quebrado",
    ],
)
def test_config_invalida_sai_como_mensagem(tmp_path, capsys, conteudo, trecho):
    config = tmp_path / "c.json"
    config.write_text(conteudo, encoding="utf-8")

    assert _watch(tmp_path, "--metres-per-pixel", "0.01", "--config", config) == 1

    saida = capsys.readouterr()
    assert trecho in saida.err
    assert saida.out == ""


@pytest.mark.parametrize("opcao", ["--config", "--calibration"])
def test_arquivo_de_entrada_inexistente_sai_como_mensagem(tmp_path, capsys, opcao):
    escala = [] if opcao == "--calibration" else ["--metres-per-pixel", "0.01"]

    assert _watch(tmp_path, *escala, opcao, tmp_path / "ausente.json") == 1

    saida = capsys.readouterr()
    assert "ausente.json" in saida.err
    assert saida.out == ""
