"""Religação de tracks fragmentados por aparência efêmera.

## O problema medido

Rodando o orquestrador nos clipes do CAVIAR, dois terços das retiradas
legítimas de bagagem viraram acusação de furto. A causa não é limiar mal
ajustado: o dono deixa a mala, sai de cena, o track morre, e cinco segundos
depois ele volta com um id novo. A camada de lógica recebe dois tracks e não
tem nenhuma informação que os ligue, então trata o dono como estranho.

## O que este módulo NÃO é

Não é reconhecimento facial, que está permanentemente fora de escopo. Não
identifica pessoas, não consulta banco de dados, e não produz nada que
sobreviva ao processamento de um vídeo. A assinatura é um histograma de cor
de 48 dimensões, descartada ao fim da sessão, e serve só para responder "este
track é a continuação daquele?" dentro do mesmo clipe.

## Por que histograma de cor e não embedding profundo

A caixa de pessoa no CAVIAR tem cerca de 14x32 pixels. OSNet espera 256x128 —
ampliar oito vezes entrega interpolação, não informação. Histograma de cor por
metades (torso e pernas) é o que a literatura de re-ID usava antes de haver
resolução para redes profundas, e é o que esses 448 pixels comportam. Em
material de resolução moderna, troque por um embedding aprendido.

## As três guardas, e por que nenhuma basta sozinha

Medido em `LeftBag`, com perfis médios de cinco tracks:

| par | similaridade | temporal | |
|---|---|---|---|
| id3 x id5 | 0,990 | disjuntos | mesma pessoa, deve ligar |
| id1 x id2 | **0,992** | coexistem em 517 frames | pessoas distintas, não pode ligar |

O par de similaridade **mais alta** é justamente o que não pode ser ligado.
Aparência sozinha erraria. Daí:

1. **Disjunção temporal.** Só é candidato o track que terminou antes deste
   começar. Dois tracks simultâneos são duas pessoas, por definição.
2. **Margem, não valor absoluto.** Todas as similaridades ficam acima de 0,87,
   porque o fundo da cena domina o histograma em crops pequenos. O que
   discrimina é a distância para o segundo colocado.
3. **Plausibilidade física.** Reaparecer a trinta metros do ponto de saída
   meio segundo depois não é a mesma pessoa.

## A assimetria de erro que define os limiares

Não ligar quando deveria custa um alarme falso, que o operador descarta em
dez segundos. Ligar quando não deveria faz um ladrão herdar o grupo da vítima,
e o furto real **fica silencioso** — o sistema falha na única coisa que
deveria fazer.

Os dois erros não são simétricos, então os limiares são deliberadamente
conservadores. Na dúvida, não liga: é a regra P3 do projeto aplicada aqui.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np

from .config import ReidConfig
from .party import cobre, excede
from .types import Point

HUE_BINS = 12
SAT_BINS = 6
VAL_BINS = 6
BODY_SPLITS = 2
SIGNATURE_SIZE = BODY_SPLITS * (HUE_BINS + SAT_BINS + VAL_BINS)

MIN_CROP_PIXELS = 24


@dataclass(frozen=True)
class Appearance:
    """Assinatura de aparência com escopo de sessão.

    Não é biometria: não identifica uma pessoa, só permite perguntar se dois
    tracks do mesmo vídeo são a continuação um do outro. Descartada ao fim do
    processamento.
    """

    signature: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.signature) != SIGNATURE_SIZE:
            raise ValueError(
                f"assinatura deve ter {SIGNATURE_SIZE} dimensões, tem {len(self.signature)}"
            )


def describe(crop: np.ndarray) -> Appearance | None:
    """Histograma HSV das metades superior e inferior do recorte.

    Separar torso de pernas é o que dá poder discriminativo em resolução
    baixa: uma pessoa de camiseta clara e calça escura tem perfil diferente de
    outra de camiseta escura e calça clara, mesmo com o mesmo histograma
    global.

    Devolve `None` para recortes pequenos demais para carregar informação.
    """
    if crop.ndim != 3 or crop.size < MIN_CROP_PIXELS * 3:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    partes: list[np.ndarray] = []

    for metade in np.array_split(hsv, BODY_SPLITS, axis=0):
        if metade.size == 0:
            return None
        for canal, bins, topo in ((0, HUE_BINS, 180), (1, SAT_BINS, 256), (2, VAL_BINS, 256)):
            contagem, _ = np.histogram(metade[:, :, canal], bins=bins, range=(0, topo))
            partes.append(contagem / max(contagem.sum(), 1))

    return Appearance(signature=tuple(float(v) for v in np.concatenate(partes)))


def similarity(a: Appearance, b: Appearance) -> float:
    """Cosseno entre assinaturas. Sempre em [0, 1] — histogramas não têm sinal."""
    va = np.asarray(a.signature)
    vb = np.asarray(b.signature)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def average(appearances: Sequence[Appearance]) -> Appearance:
    """Perfil médio de um track. Um frame isolado é ruidoso demais."""
    if not appearances:
        raise ValueError("não há aparências para promediar")
    media = np.mean([a.signature for a in appearances], axis=0)
    return Appearance(signature=tuple(float(v) for v in media))


@dataclass
class TrackWindow:
    """Janela de vida de um track e o que se sabe da aparência dele.

    `seq` é a ordem de criação da janela na sessão: `_match` percorre as
    candidatas nessa ordem, a mesma da sessão que nunca tira janela da RAM.
    """

    track_id: int
    first_t: float
    last_t: float
    last_position: Point
    samples: list[Appearance]
    seq: int = 0

    def profile(self) -> Appearance | None:
        return average(self.samples) if self.samples else None


@dataclass(frozen=True)
class Resolution:
    """O que o religador concluiu sobre um track.

    `settled` é falso enquanto não há amostras suficientes para um perfil
    confiável, ou até vencer `max_settle_s` desde a primeira amostra. Antes
    disso o track existe, mas não deve receber posse de bagagem — um perfil
    de um frame só é ruído.
    """

    canonical_id: int
    settled: bool
    linked_from: int | None = None
    similarity: float | None = None
    margin: float | None = None


class TrackLinker:
    """Liga tracks fragmentados dentro de uma sessão.

    Todo o estado é descartado quando o objeto sai de escopo. Nada persiste
    entre vídeos, e nada identifica pessoa alguma fora deste clipe.

    Com `archive_call` (o arquivo terminal opt-in da sessão, #192), a janela
    **sem amostra de aparência** de track sem uso há mais que a janela de
    ociosidade sai da RAM por `expire` (id, instantes, última posição no chão
    e ordem de criação; nunca assinatura) e volta na próxima observação
    daquele track, antes da decisão. Janela sem amostra não tem perfil, então
    nunca pontua em `_match`, e só o próprio track aponta para ela: tirá-la
    da RAM não muda religação nenhuma.

    Janela com amostra e pendente guardam assinatura, que não vai ao disco
    (PRIVACY.md). Com arquivo, `esquece_aparencia` descarta a assinatura
    quando ela não serve mais a religação nenhuma, e só o resto da janela
    segue para o disco.
    """

    def __init__(
        self,
        config: ReidConfig | None = None,
        *,
        archive_call: Callable[..., Any] | None = None,
    ) -> None:

        self._config = config or ReidConfig()
        self._windows: dict[int, TrackWindow] = {}
        self._canonical: dict[int, int] = {}
        self._pending: dict[int, list[Appearance]] = {}
        self._pending_since: dict[int, float] = {}
        self._next_seq = 0
        self._archive_call = archive_call
        self._sem_amostra: dict[int, None] = {}
        """Só com arquivo: janelas sem amostra, da usada há mais tempo à mais recente."""

    def _nova_janela(
        self, track_id: int, t: float, position: Point, samples: list[Appearance]
    ) -> None:
        self._canonical[track_id] = track_id
        self._windows[track_id] = TrackWindow(
            track_id=track_id,
            first_t=t,
            last_t=t,
            last_position=position,
            samples=samples,
            seq=self._next_seq,
        )
        self._next_seq += 1
        if self._archive_call is not None and not samples:
            self._sem_amostra[track_id] = None

    def _restaura(self, track_id: int) -> int | None:
        """Traz do arquivo a janela ociosa do track, se houver."""
        if self._archive_call is None or track_id in self._pending:
            return None
        guardada = self._archive_call("idle_reid_window", track_id)
        if guardada is None:
            return None
        first_t, last_t, position, seq = guardada
        # RAM antes de apagar do disco: a janela nunca fica sem lugar.
        self._canonical[track_id] = track_id
        self._windows[track_id] = TrackWindow(track_id, first_t, last_t, position, [], seq)
        self._sem_amostra[track_id] = None
        self._archive_call("unspill_reid_window", track_id)
        return track_id

    def expire(self, cutoff: float) -> int:
        """Leva ao arquivo as janelas sem amostra usadas antes de `cutoff`.

        Devolve quantas. Sem arquivo é operação nula. A RAM só é liberada
        depois da gravação.
        """
        if self._archive_call is None:
            return 0
        ociosas = []
        for track_id in self._sem_amostra:
            window = self._windows[track_id]
            if window.last_t >= cutoff:
                break
            ociosas.append(window)
        if not ociosas:
            return 0
        self._archive_call("spill_reid_windows", ociosas)
        for window in ociosas:
            del self._sem_amostra[window.track_id]
            del self._windows[window.track_id]
            del self._canonical[window.track_id]
        return len(ociosas)

    def esquece_aparencia(self, t: float, idle_s: float) -> int:
        """Descarta a assinatura de quem está fora de cena e do alcance da religação.

        Só com arquivo; devolve quantas janelas saíram da RAM.

        - Pendente que sumiu antes de fechar o perfil é esquecido. Ele foi
          visto pela última vez antes de `max_settle_s` do nascimento, senão
          teria fechado. Se o mesmo id voltar, recomeça como track novo.
        - Janela com amostra vai ao arquivo **sem a assinatura** quando nenhum
          track, nem os pendentes de agora nem os que ainda vão nascer, pode
          religar a ela (`reid.max_gap_s`). Se o mesmo id voltar, mantém a
          identidade e o perfil recomeça das amostras novas.

        Supõe o relógio da sessão sem recuo. A RAM só é liberada depois da
        gravação.
        """
        if self._archive_call is None:
            return 0
        corte = t - idle_s
        for track_id in [
            p
            for p, nasceu in self._pending_since.items()
            if nasceu + self._config.max_settle_s < corte
        ]:
            del self._pending_since[track_id]
            del self._pending[track_id]

        # A disjunção de `_match` conta do nascimento, não do fim do perfil.
        nascimento = min(self._pending_since.values(), default=t)
        fora = [
            w
            for w in self._windows.values()
            if w.samples
            and w.last_t < corte
            and excede(nascimento - w.last_t, self._config.max_gap_s)
        ]
        if not fora:
            return 0
        self._archive_call("spill_reid_windows", [replace(w, samples=[]) for w in fora])
        for window in fora:
            del self._windows[window.track_id]
            # Os ids religados a ela seguem apontando para a identidade.
            del self._canonical[window.track_id]
        return len(fora)

    def observe(
        self,
        track_id: int,
        t: float,
        position: Point,
        appearance: Appearance | None,
    ) -> Resolution:
        """Registra uma observação e devolve o id canônico do track."""
        known = self._canonical.get(track_id)
        if known is None:
            known = self._restaura(track_id)
        elif known not in self._windows:
            # Id religado cuja identidade saiu por `esquece_aparencia`.
            known = self._restaura(known)
        if known is not None:
            window = self._windows[known]
            window.last_t = t
            window.last_position = position
            if appearance is not None and len(window.samples) < self._config.max_samples:
                window.samples.append(appearance)
            if known in self._sem_amostra:
                # Fim da fila de uso; com amostra, só `esquece_aparencia` a tira.
                del self._sem_amostra[known]
                if not window.samples:
                    self._sem_amostra[known] = None
            return Resolution(canonical_id=known, settled=True)

        if appearance is None:
            # Sem assinatura nunca haverá religação, então esperar não compra
            # nada: o track vira canônico de si mesmo e segue. Degrada para o
            # comportamento anterior ao re-ID, que é o lado seguro do erro.
            self._nova_janela(track_id, t, position, [])
            return Resolution(canonical_id=track_id, settled=True)

        amostras = self._pending.setdefault(track_id, [])
        nasceu_em = self._pending_since.setdefault(track_id, t)
        amostras.append(appearance)
        # `min_samples` conta quadros: a 25 fps são 0,36 s, a 3 fps são 3 s, e
        # enquanto isso o track fica fora de `people`. O prazo em segundos
        # limita essa espera independentemente da fonte (auditoria 2026-11-24).
        if len(amostras) < self._config.min_samples and not cobre(
            t - nasceu_em, self._config.max_settle_s
        ):
            return Resolution(canonical_id=track_id, settled=False)

        perfil = average(amostras)
        del self._pending_since[track_id]
        alvo, score, margem = self._match(track_id, nasceu_em, t, position, perfil)
        del self._pending[track_id]

        if alvo is None:
            self._nova_janela(track_id, t, position, amostras)
            return Resolution(canonical_id=track_id, settled=True)

        self._canonical[track_id] = alvo
        window = self._windows[alvo]
        window.last_t = t
        window.last_position = position
        window.samples.extend(amostras[: self._config.max_samples - len(window.samples)])
        return Resolution(
            canonical_id=alvo,
            settled=True,
            linked_from=alvo,
            similarity=score,
            margin=margem,
        )

    def _match(
        self,
        track_id: int,
        born_t: float,
        t: float,
        position: Point,
        perfil: Appearance,
    ) -> tuple[int | None, float, float]:
        """As três guardas. Devolve (alvo, similaridade, margem).

        A disjunção é medida contra `born_t`, o instante em que o track novo
        apareceu, e não contra `t`, em que ele terminou de acumular perfil.
        Usar `t` deixaria passar um candidato que esteve em cena durante os
        primeiros frames do track novo — dois tracks vivos ao mesmo tempo, que
        é justamente o caso impossível de religar.
        """
        candidatos: list[TrackWindow] = []
        for window in self._windows.values():
            if window.track_id == track_id:
                continue

            gap = born_t - window.last_t
            # Guarda 1: tracks simultâneos são duas pessoas, por definição.
            if gap <= 0.0 or excede(gap, self._config.max_gap_s):
                continue

            # Guarda 3: reaparecer longe demais rápido demais não é a mesma pessoa.
            alcance = self._config.max_speed_ms * gap + self._config.position_slack_m
            if window.last_position.distance_to(position) > alcance:
                continue

            candidatos.append(window)

        if not candidatos:
            return None, 0.0, 0.0

        # Em ordem de criação: a janela que volta do arquivo entra no fim do
        # dicionário, e o desempate do `sorted` estável abaixo não pode
        # depender disso. Sem arquivo a ordem do dicionário já é essa.
        candidatos.sort(key=lambda w: w.seq)
        perfis = [(w.profile(), w.track_id) for w in candidatos]
        scores = sorted(
            ((similarity(perfil, p), tid) for p, tid in perfis if p is not None),
            key=lambda par: par[0],
            reverse=True,
        )
        if not scores:
            return None, 0.0, 0.0
        melhor, alvo = scores[0]
        segundo = scores[1][0] if len(scores) > 1 else 0.0
        margem = melhor - segundo

        if melhor < self._config.min_similarity:
            return None, melhor, margem

        # Guarda 2: o valor absoluto não discrimina porque o fundo da cena
        # domina o histograma. O que discrimina é a distância para o segundo.
        # Empate significa que não se sabe, e não saber suprime a religação.
        if len(scores) > 1 and margem < self._config.min_margin:
            return None, melhor, margem

        return alvo, melhor, margem

    def canonical(self, track_id: int) -> int:
        return self._canonical.get(track_id, track_id)

    def links(self) -> dict[int, int]:
        """Mapa de id bruto para canônico, só onde houve religação."""
        return {raw: canon for raw, canon in self._canonical.items() if raw != canon}
