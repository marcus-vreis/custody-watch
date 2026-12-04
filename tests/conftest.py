"""Fixtures compartilhadas entre módulos de teste."""

import pytest

from tests.sessoes_192 import SessoesLongas


@pytest.fixture(scope="session")
def sessoes_192(tmp_path_factory):
    """Sessões longas da #192, uma por cena e modo, rodadas sob demanda."""
    return SessoesLongas(tmp_path_factory.mktemp("sessoes-192"))
