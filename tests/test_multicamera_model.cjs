"use strict";
const test = require("node:test"), assert = require("node:assert/strict");
const {formatSeconds, originLabel, mediaLabel, missingFacts, cardFacts, inspectionFacts, trackLabel, trackTitle, mapScene} =
  require("../src/custody_watch/assets/multicamera_model.js");
const {mapPosition} = require("../src/custody_watch/assets/map_positions.js");

const track = (id, point, extra = {}) => ({
  track_key: {local_track_id: id, segment_id: "s1"}, cls: "person", projected_position_m: point,
  position_status: "ground_contact_unknown", ...extra,
});

test("segundos em pt-BR com duas casas", () => {
  assert.equal(formatSeconds(1.5), "1,50 s");
  assert.equal(formatSeconds(1234.567), "1.234,57 s");
});

test("origem e mídia: oracle vence, sintético, senão detector", () => {
  assert.equal(originLabel({mode: "oracle", provenance: "synthetic"}), "ORACLE / GABARITO");
  assert.equal(originLabel({mode: "detector", provenance: "synthetic"}), "SINTÉTICO");
  assert.equal(originLabel({mode: "detector", provenance: "model"}), "PREDIÇÕES DO DETECTOR");
  assert.deepEqual(["schematic", "video", "x"].map(mediaLabel),
    ["Esquema sintético · sem vídeo", "Vídeo gravado · IDs locais", "Vídeo indisponível"]);
});

test("fatos ausentes seguem a ordem posição, calibração, cobertura", () => {
  assert.deepEqual(missingFacts({}), ["posição desconhecida", "sem calibração comum", "cobertura desconhecida"]);
  assert.deepEqual(missingFacts({position_m: [0, 0], projection_frame_id: "f", coverage_m: []}), []);
});

test("cartão sem imagem não inventa quadro", () => {
  const camera = {mode: "oracle", media_kind: "video", clock: {uncertainty_s: null}, position_m: [0, 0], projection_frame_id: "f", coverage_m: []};
  const facts = cardFacts(camera, {image: null});
  assert.deepEqual([facts.frame, facts.age, facts.clock],
    ["Imagem ausente", "Sem quadro para inspecionar", "Sincronização: precisão desconhecida"]);
  const withImage = cardFacts({...camera, clock: {uncertainty_s: 0.25}}, {image: {frame_index: 2, t: 1, age_s: 0}});
  assert.deepEqual([withImage.frame, withImage.age, withImage.clock], ["Quadro 2 · 1,00 s", "Idade 0,00 s", "Incerteza do relógio ±0,25 s"]);
});

test("modal: título, origem, relógio histórico e resolução do esquema", () => {
  const target = {camera_id: "C1", segment_id: "s1", frame_index: 3, mode: "oracle", t: 1, media_t: 2, age_s: 3, historical: true, kind: "schematic"};
  assert.deepEqual(inspectionFacts(target), {
    title: "C1 · quadro 3", origin: "ORACLE / GABARITO · segmento s1",
    clock: "HISTÓRICO · imagem 1,00 s · mídia 2,00 s · idade ao abrir 3,00 s",
    alt: "C1 · s1 · quadro 3", resolution: "Esquema sintético vetorial · sem vídeo",
  });
  assert.equal(inspectionFacts({...target, historical: false, kind: "video"}).resolution, null);
  assert.match(inspectionFacts({...target, historical: false}).clock, /^QUADRO OBSERVADO/);
});

test("rótulo da track sempre marca posição incerta; histórica traz a idade", () => {
  const t = track(7, [1, 1], {age_s: 2});
  assert.equal(trackLabel("C1", t, false), "C1 · #7 · ?");
  assert.equal(trackLabel("C1", t, true), "C1 · #7 · ? · há 2,00 s");
  assert.equal(trackTitle(t, "R"), "Pessoa · R · segmento s1 · projeção diagnóstica; contato no chão não verificado · ground_contact_unknown");
  assert.match(trackTitle({...t, cls: "outro"}, "R"), /^outro · /);
});

test("cena: sem diagnóstico não há pontos nem expansão dos limites", () => {
  const snapshots = [{camera_id: "C1", tracks: [track(1, [20, 30])], last_tracks: []}];
  const scene = mapScene({cameras: [], snapshots, history: false, diagnostics: false, position: mapPosition});
  assert.deepEqual(scene.bounds, {minX: -1, maxX: 9, minY: -1, maxY: 7});
  assert.equal(scene.displayed[0][0].position, null);
  assert.match(scene.summary, /^1 observações atuais .* 0 históricas selecionadas\. Projeções ocultas\./);
});

test("cena: diagnóstico expande limites e projeta para a moldura", () => {
  const snapshots = [{camera_id: "C1", tracks: [track(1, [20, 30])], last_tracks: []}];
  const scene = mapScene({cameras: [{coverage_m: [[-5, 0]], position_m: [1, 2]}], snapshots, history: false, diagnostics: true, position: mapPosition});
  assert.deepEqual(scene.bounds, {minX: -6, maxX: 21, minY: -1, maxY: 31});
  assert.equal(scene.x(-6), 52);
  assert.equal(scene.x(21), 52 + 535);
  assert.equal(scene.y(-1), 365);
  assert.equal(scene.y(31), 50);
  assert.match(scene.summary, /DIAGNÓSTICO: projeções sem contato verificado com o chão\.$/);
});

test("cena: histórico só traz tracks que não estão ativas", () => {
  const active = track(1, [1, 1]), old = track(2, [2, 2]);
  const snapshots = [{camera_id: "C1", tracks: [active], last_tracks: [active, old]}];
  const without = mapScene({cameras: [], snapshots, history: false, diagnostics: true, position: mapPosition});
  const withHistory = mapScene({cameras: [], snapshots, history: true, diagnostics: true, position: mapPosition});
  assert.deepEqual(without.displayed[0].map(i => i.old), [false]);
  assert.deepEqual(withHistory.displayed[0].map(i => [i.track.track_key.local_track_id, i.old]), [[1, false], [2, true]]);
  assert.match(withHistory.summary, /1 históricas selecionadas/);
});
