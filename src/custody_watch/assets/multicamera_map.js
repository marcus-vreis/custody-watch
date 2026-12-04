"use strict";

// Desenho da planta em SVG. Só traduz a cena de `mapScene` em nós; não lê o estado do painel.
// `view`: {allCameras, selected, colors, onSelect(cameraId, nodeId)}.

function svgNode(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}

function drawMapGrid(map, bounds, colors) {
  const {minX, maxX, minY, maxY} = bounds;
  for (let i = 0; i <= 6; i++) {
    const px = MAP_FRAME.left + i * MAP_FRAME.width / 6, py = MAP_FRAME.top + i * MAP_FRAME.height / 6;
    map.append(svgNode("line", {x1: px, y1: 50, x2: px, y2: 365, stroke: colors.grid, "stroke-width": .6}));
    map.append(svgNode("line", {x1: 52, y1: py, x2: 587, y2: py, stroke: colors.grid, "stroke-width": .6}));
    map.append(svgNode("text", {x: px, y: 388, fill: colors.axis, "font-size": 10, "text-anchor": "middle"}, (minX + i * (maxX - minX) / 6).toFixed(1)));
    map.append(svgNode("text", {x: 40, y: py + 3, fill: colors.axis, "font-size": 10, "text-anchor": "end"}, (maxY - i * (maxY - minY) / 6).toFixed(1)));
  }
}

function drawMapCamera(map, scene, view, camera, color) {
  const {x, y} = scene, {colors, selected} = view;
  const opacity = selected && selected !== camera.camera_id ? .55 : 1;
  if (camera.coverage_m) map.append(svgNode("polygon", {points: camera.coverage_m.map(p => `${x(p[0])},${y(p[1])}`).join(" "), fill: color, "fill-opacity": .055, stroke: color, "stroke-opacity": opacity * .6, "stroke-dasharray": "5 4", "stroke-width": 1}));
  if (!camera.position_m) return;
  const px = x(camera.position_m[0]), py = y(camera.position_m[1]);
  const mapId = `select-map-camera-${view.allCameras.indexOf(camera)}`;
  const group = svgNode("g", {id: mapId, role: "button", tabindex: 0, "aria-label": `Selecionar ${camera.camera_id} na planta`, opacity});
  group.append(svgNode("rect", {x: px - 10, y: py - 8, width: 20, height: 16, rx: 4, fill: colors.body, stroke: color, "stroke-width": 1.5}));
  group.append(svgNode("path", {d: `M ${px + 10} ${py - 4} l 7 -3 v 14 l -7 -3 Z`, fill: color}));
  group.append(svgNode("text", {x: px, y: py + 25, fill: color, "font-size": 10, "text-anchor": "middle"}, camera.camera_id));
  const choose = () => view.onSelect(camera.camera_id, mapId);
  group.addEventListener("click", choose);
  group.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); choose(); } });
  map.append(group);
}

function drawMapTrack(map, scene, view, camera, cameraIndex, color, {track, old, position}) {
  const {x, y} = scene, {colors, selected} = view;
  const px = x(position.point[0]), py = y(position.point[1]);
  const group = svgNode("g", {opacity: selected && selected !== camera.camera_id ? .55 : 1});
  const attrs = {fill: "none", stroke: color, "stroke-width": old ? 1 : 1.8, "stroke-dasharray": "3 2"};
  if (track.cls === "person") group.append(svgNode("circle", {...attrs, cx: px, cy: py, r: 6 + cameraIndex * 2}));
  else group.append(svgNode("polygon", {...attrs, points: `${px},${py-7} ${px+7},${py} ${px},${py+7} ${px-7},${py}`}));
  const label = trackLabel(camera.camera_id, track, old), person = track.cls === "person";
  group.append(svgNode("text", {x: px + (person ? -14 : 14), y: py + (cameraIndex % 2 ? 22 : -13), "text-anchor": person ? "end" : "start", fill: color, "font-size": 10, "paint-order": "stroke", stroke: colors.halo, "stroke-width": 3}, label));
  group.append(svgNode("title", {}, trackTitle(track, label)));
  map.append(group);
}

function drawMap(map, scene, view) {
  const colorFor = camera => view.colors.cameras[view.allCameras.findIndex(c => c.camera_id === camera.camera_id) % view.colors.cameras.length];
  map.replaceChildren();
  drawMapGrid(map, scene.bounds, view.colors);
  for (const camera of scene.cameras) drawMapCamera(map, scene, view, camera, colorFor(camera));
  scene.snapshots.forEach((camera, cameraIndex) => {
    const color = colorFor(scene.cameras.find(c => c.camera_id === camera.camera_id));
    for (const item of scene.displayed[cameraIndex]) {
      if (item.position) drawMapTrack(map, scene, view, camera, cameraIndex, color, item);
    }
  });
}

if (typeof module !== "undefined") module.exports = {drawMap};
