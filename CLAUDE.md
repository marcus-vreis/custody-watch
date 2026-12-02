# CLAUDE.md

Instruções operacionais completas em [AGENTS.md](AGENTS.md); fluxo e P1–P4 em
[CONTRIBUTING.md](CONTRIBUTING.md).

## Verificação

- Testes: `.venv\Scripts\python.exe -m pytest -q` (cerca de 1,9 mil testes, ~80 s em CPU).
- Interface: `node --test` nos arquivos listados em `.github/workflows/checks.yml`.
- Hooks: `.venv\Scripts\python.exe -m pre_commit run --all-files` (inclui ruff e a suíte).
- Nunca `uv run`, `uv sync` ou `uv pip`; nunca `--no-verify`. No PowerShell, ponha
  `.venv\Scripts` e `Git\usr\bin` no PATH e `PYTHONPATH=src` do worktree (ver AGENTS.md).
- Armadilhas locais: sem `PYTHONIOENCODING=utf-8`, 5 testes de `tests/test_benchmark_scenarios.py`
  falham por decode cp1252 no subprocess; o hook de pytest exige `.venv\Scripts` no PATH.
- CI: workflow `checks`. PRs de forks exigem aprovação do run antes de rodar.

## Convenções

- Código, mensagens e docs em português; Conventional Commits; merge commit "Merge pull request #N".
- Bug: teste que reproduz antes da correção. Nunca enfraquecer assert para passar.
- Preservar P1–P4 (posse só por vínculo forte; bagagem parada é âncora; incerteza suprime alerta; flags descrevem relações, não pessoas).
- Servidores (`servidor.py`, `multicamera_server.py`): Host ausente/inválido → 421; HTTP/0.9 e caminho inválido → 400.
- Métricas citam arquivo de resultado, modo, split, seed e nº de runs; recortes oracle não provam detector.

## Leitura

README → CONTRIBUTING → AGENTS → MULTICAMERA → PUBLIC_DATASET_VALIDATION → EVALUATION_HISTORY.
