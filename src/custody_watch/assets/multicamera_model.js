"use strict";

// Dados do painel multicâmera sem DOM: textos dos cartões e do modal, rótulos de tracks e
// a cena da planta (o que desenhar, onde e com que limites). Desenho e transporte ficam em
// `multicamera_map.js`, `multicamera_cards.js` e `multicamera_transport.js`.

const CAMERA_STATUS_LABELS = {
  not_started: "Não iniciada", observed: "Quadro disponível", missing: "Quadro ausente",
  stale: "Sem quadro recente", completed: "Gravação concluída", unavailable: "Sem observações",
};
const TRACK_KIND_LABELS = {person: "Pessoa", suitcase: "Mala", backpack: "Mochila", handbag: "Bolsa"};

const formatSeconds = value => `${Number(value).toLocaleString("pt-BR", {minimumFractionDigits: 2, maximumFractionDigits: 2})} s`;

function originLabel(item) {
  if (item.mode === "oracle") return "ORACLE / GABARITO";
  return item.provenance === "synthetic" ? "SINTÉTICO" : "PREDIÇÕES DO DETECTOR";
}

function mediaLabel(kind) {
  if (kind === "schematic") return "Esquema sintético · sem vídeo";
  return kind === "video" ? "Vídeo gravado · IDs locais" : "Vídeo indisponível";
}

function missingFacts(camera) {
  const missing = [];
  if (!camera.position_m) missing.push("posição desconhecida");
  if (!camera.projection_frame_id) missing.push("sem calibração comum");
  if (!camera.coverage_m) missing.push("cobertura desconhecida");
  return missing;
}

// Textos do cartão de uma câmera; `snapshot.image` ausente vira "Imagem ausente".
function cardFacts(camera, snapshot) {
  const image = snapshot.image;
  return {
    origin: originLabel(camera),
    media: mediaLabel(camera.media_kind),
    missing: missingFacts(camera),
    frame: image ? `Quadro ${image.frame_index} · ${formatSeconds(image.t)}` : "Imagem ausente",
    age: image ? `Idade ${formatSeconds(image.age_s)}` : "Sem quadro para inspecionar",
    clock: camera.clock.uncertainty_s === null
      ? "Sincronização: precisão desconhecida"
      : `Incerteza do relógio ±${formatSeconds(camera.clock.uncertainty_s)}`,
  };
}

// Textos do modal de inspeção, a partir do alvo congelado em `inspectionTarget`.
function inspectionFacts(target) {
  return {
    title: `${target.camera_id} · quadro ${target.frame_index}`,
    origin: `${originLabel(target)} · segmento ${target.segment_id}`,
    clock: `${target.historical ? "HISTÓRICO" : "QUADRO OBSERVADO"} · imagem ${formatSeconds(target.t)} · mídia ${formatSeconds(target.media_t)} · idade ao abrir ${formatSeconds(target.age_s)}`,
    alt: `${target.camera_id} · ${target.segment_id} · quadro ${target.frame_index}`,
    resolution: target.kind === "schematic" ? "Esquema sintético vetorial · sem vídeo" : null,
  };
}

// A posição é sempre incerta ("?"): a projeção não tem contato verificado com o chão.
function trackLabel(cameraId, track, old) {
  const age = old ? ` · há ${formatSeconds(track.age_s)}` : "";
  return `${cameraId} · #${track.track_key.local_track_id} · ?${age}`;
}

function trackTitle(track, label) {
  const kind = TRACK_KIND_LABELS[track.cls] || track.cls;
  return `${kind} · ${label} · segmento ${track.track_key.segment_id} · projeção diagnóstica; contato no chão não verificado · ${track.position_status}`;
}

const trackKeyOf = track => JSON.stringify(track.track_key);

const MAP_FRAME = {left: 52, width: 535, top: 50, height: 315};

// Cena da planta de um andar. `position(track, diagnostics)` decide se a projeção aparece
// (`mapPosition`); sem diagnóstico nenhuma posição é desenhada.
function mapScene({cameras, snapshots, history, diagnostics, position}) {
  const points = cameras.flatMap(c => [...(c.coverage_m || []), ...(c.position_m ? [c.position_m] : [])]);
  const displayed = snapshots.map(camera => {
    const active = new Set(camera.tracks.map(trackKeyOf));
    const tracks = camera.tracks.map(track => ({track, old: false}));
    if (history) for (const track of camera.last_tracks) {
      if (!active.has(trackKeyOf(track))) tracks.push({track, old: true});
    }
    return tracks.map(item => ({...item, position: position(item.track, diagnostics)}));
  });
  for (const tracks of displayed) for (const item of tracks) {
    if (item.position) points.push(item.position.point);
  }
  const current = snapshots.flatMap(camera => camera.tracks);
  const historical = displayed.flat().filter(item => item.old).length;
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const minX = Math.min(0, ...xs) - 1, maxX = Math.max(8, ...xs) + 1;
  const minY = Math.min(0, ...ys) - 1, maxY = Math.max(6, ...ys) + 1;
  return {
    cameras, snapshots, displayed,
    summary: `${current.length} observações atuais com posição não qualificada; ${historical} históricas selecionadas. ${diagnostics ? "DIAGNÓSTICO: projeções sem contato verificado com o chão." : "Projeções ocultas. Câmeras e cobertura permanecem visíveis."}`,
    bounds: {minX, maxX, minY, maxY},
    x: value => MAP_FRAME.left + (value - minX) / (maxX - minX) * MAP_FRAME.width,
    y: value => MAP_FRAME.top + MAP_FRAME.height - (value - minY) / (maxY - minY) * MAP_FRAME.height,
  };
}

if (typeof module !== "undefined") {
  module.exports = {
    CAMERA_STATUS_LABELS, TRACK_KIND_LABELS, MAP_FRAME, formatSeconds, originLabel, mediaLabel, missingFacts,
    cardFacts, inspectionFacts, trackLabel, trackTitle, mapScene,
  };
}
