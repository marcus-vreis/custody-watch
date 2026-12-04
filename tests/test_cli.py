"""CLI unificada: despacho para custody_watch.comandos, sem arquivo fora do pacote."""

import subprocess
import sys
import tomllib
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from custody_watch import cli

RAIZ = Path(__file__).resolve().parents[1]
SUBCOMANDOS = {
    "watch": "custody_watch.comandos.watch_video",
    "serve": "custody_watch.comandos.serve",
    "replay": "custody_watch.comandos.replay_multicamera",
    "lab": "custody_watch.comandos.serve_multicamera",
    "evaluate": "custody_watch.comandos.evaluate_recorded",
    "webhook": "custody_watch.comandos.export_webhook",
    "purge": "custody_watch.journal_retention",
}
PACOTE = Path(cli.__file__).resolve().parent


@pytest.fixture
def chamadas(monkeypatch):
    """Substitui import_module por um módulo falso e registra módulo e sys.argv."""
    registro = []

    def importa(nome):
        def main():
            registro.append({"modulo": nome, "argv": list(sys.argv)})
            return 0

        return SimpleNamespace(main=main)

    monkeypatch.setattr(cli, "import_module", importa)
    return registro


def test_ajuda_lista_todos_os_subcomandos(capsys):
    assert cli.main(["--help"]) == 0
    saida = capsys.readouterr().out
    for nome in [*SUBCOMANDOS, "demo"]:
        assert nome in saida


def test_sem_argumentos_lista_subcomandos(capsys):
    assert cli.main([]) == 0
    assert "demo" in capsys.readouterr().out


def test_subcomando_desconhecido_falha_com_mensagem(capsys):
    codigo = cli.main(["inexistente"])
    assert codigo != 0
    erro = capsys.readouterr().err
    assert "inexistente" in erro


@pytest.mark.parametrize(("nome", "modulo"), SUBCOMANDOS.items())
def test_argumentos_sao_repassados_intactos(chamadas, nome, modulo):
    assert cli.main([nome, "--port", "9", "entrada.json", "--flag"]) == 0
    (chamada,) = chamadas
    assert chamada["modulo"] == modulo
    assert chamada["argv"] == [f"custody-watch {nome}", "--port", "9", "entrada.json", "--flag"]


@pytest.mark.parametrize("nome", ["serve", "lab", "demo"])
def test_allowed_host_chega_ao_script(chamadas, nome):
    assert cli.main([nome, "--allowed-host", "a.local", "--allowed-host", "b.local"]) == 0
    (chamada,) = chamadas
    assert chamada["argv"][-4:] == ["--allowed-host", "a.local", "--allowed-host", "b.local"]


def test_help_do_subcomando_vai_para_o_script(chamadas):
    cli.main(["serve", "--help"])
    assert chamadas[0]["argv"][1:] == ["--help"]


def test_sys_argv_restaurado_apos_execucao(chamadas):
    antes = list(sys.argv)
    cli.main(["serve", "--x"])
    assert sys.argv == antes


def _com_main(monkeypatch, main):
    monkeypatch.setattr(cli, "import_module", lambda nome: SimpleNamespace(main=main))


def test_sys_argv_restaurado_mesmo_com_excecao(monkeypatch):
    def explode():
        raise RuntimeError("falha do comando")

    _com_main(monkeypatch, explode)
    antes = list(sys.argv)
    with pytest.raises(RuntimeError):
        cli.main(["serve"])
    assert sys.argv == antes


def test_system_exit_do_comando_vira_codigo_de_retorno(monkeypatch):
    def sai():
        raise SystemExit(3)

    _com_main(monkeypatch, sai)
    assert cli.main(["serve"]) == 3


def test_system_exit_sem_codigo_vira_zero(monkeypatch):
    def sai():
        raise SystemExit

    _com_main(monkeypatch, sai)
    assert cli.main(["serve"]) == 0


def test_system_exit_com_mensagem_vira_um(monkeypatch, capsys):
    def sai():
        raise SystemExit("motivo")

    _com_main(monkeypatch, sai)
    assert cli.main(["serve"]) == 1
    assert "motivo" in capsys.readouterr().err


def test_demo_resolve_cadastro_do_fixture_existente(chamadas):
    assert cli.main(["demo", "--port", "9999"]) == 0
    (chamada,) = chamadas
    assert chamada["modulo"] == "custody_watch.comandos.serve_multicamera"
    registry = Path(chamada["argv"][1])
    assert registry == RAIZ / "tests" / "fixtures" / "multicamera" / "two-cameras" / "registry.json"
    assert registry.is_file()
    assert chamada["argv"][2:] == ["--port", "9999"]


def test_subcomandos_cobrem_so_modulos_dentro_do_pacote():
    """Nenhum subcomando pode apontar para código fora de src/custody_watch."""
    for nome, (modulo, _) in cli.SUBCOMANDOS.items():
        assert modulo.startswith("custody_watch."), nome
        arquivo = Path(import_module(modulo).__file__).resolve()
        assert PACOTE in arquivo.parents, (nome, arquivo)
        assert callable(import_module(modulo).main), nome


def test_pacote_nao_referencia_scripts_nem_tests_em_tempo_de_execucao():
    """Em wheel não há scripts/ nem tests/: código do pacote não pode depender deles."""
    for arquivo in PACOTE.rglob("*.py"):
        texto = arquivo.read_text(encoding="utf-8")
        assert '"scripts"' not in texto, arquivo.name
        # cli.py cita tests/ só no fallback do fixture, usado no checkout.
        if arquivo.name != "cli.py":
            assert '"tests"' not in texto, arquivo.name


def test_wheel_leva_o_fixture_do_demo_para_onde_o_cli_procura():
    pyproject = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))
    inclui = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    destino = Path(inclui["tests/fixtures/multicamera/two-cameras"])
    assert (RAIZ / destino / "registry.json").parent.name == "two-cameras"
    assert destino == Path("src/custody_watch/demo/two-cameras")
    assert cli._DEMO_NO_PACOTE == PACOTE / "demo" / "two-cameras" / "registry.json"
    assert (RAIZ / "tests/fixtures/multicamera/two-cameras/registry.json").is_file()


@pytest.mark.parametrize("nome", [*SUBCOMANDOS, "demo"])
def test_help_roda_de_outro_diretorio_sem_o_checkout(tmp_path, nome):
    """Em subprocesso isolado do cwd: só o pacote importado pode ser necessário."""
    codigo = f"import sys; from custody_watch.cli import main; sys.exit(main([{nome!r}, '--help']))"
    resultado = subprocess.run(
        [sys.executable, "-c", codigo], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert resultado.returncode == 0, resultado.stderr
    assert "usage" in resultado.stdout.lower() or "uso" in resultado.stdout.lower()


def test_demo_sem_fixture_vira_codigo_2(monkeypatch, tmp_path, chamadas, capsys):
    monkeypatch.setattr(cli, "DEMO_REGISTRY", tmp_path / "ausente.json")
    assert cli.main(["demo"]) == 2
    assert "demo" in capsys.readouterr().err
    assert chamadas == []


def test_importar_cli_nao_carrega_cv2():
    codigo = (
        "import sys; import custody_watch.cli; "
        "pesados = [m for m in ('cv2', 'ultralytics', 'torch') if m in sys.modules]; "
        "sys.exit(1 if pesados else 0)"
    )
    resultado = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True)
    assert resultado.returncode == 0, resultado.stderr


def test_integracao_replay_help_real(capsys):
    assert cli.main(["replay", "--help"]) == 0
    saida = capsys.readouterr().out
    assert "usage" in saida.lower()
    assert "registry" in saida.lower()
