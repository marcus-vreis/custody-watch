"""Saída da linha de comando fica dentro do diretório de trabalho."""

import pytest

from custody_watch.saida import resolve_output_dir


def test_relativo_resolve_dentro_do_diretorio_de_trabalho(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_output_dir("outputs/x") == (tmp_path / "outputs" / "x").resolve()


def test_absoluto_dentro_do_diretorio_de_trabalho_e_aceito(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_output_dir(tmp_path / "a") == (tmp_path / "a").resolve()


@pytest.mark.parametrize("destino", ["../fora", "a/../../fora"])
def test_relativo_que_sai_do_diretorio_e_recusado(tmp_path, monkeypatch, destino):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="fora do diretório de trabalho"):
        resolve_output_dir(destino)


def test_absoluto_fora_do_diretorio_e_recusado(tmp_path, monkeypatch):
    trabalho = tmp_path / "trabalho"
    trabalho.mkdir()
    monkeypatch.chdir(trabalho)
    with pytest.raises(ValueError, match="fora do diretório de trabalho"):
        resolve_output_dir(tmp_path / "outro")


def test_o_proprio_diretorio_de_trabalho_e_recusado(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        resolve_output_dir(".")
