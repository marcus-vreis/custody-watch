"use strict";
const test = require("node:test"), assert = require("node:assert/strict");
const {createReplayTransport} = require("../src/custody_watch/assets/multicamera_transport.js");

const timeline = {start_s: 0, end_s: 10};
function setup() {
  const calls = [], events = [];
  const fetch = (url, {signal}) => new Promise((resolve, reject) => {
    const call = {url, signal, resolve: json => resolve({ok: true, json: async () => json}), respond: r => resolve(r)};
    signal.addEventListener("abort", () => reject(Object.assign(new Error("x"), {name: "AbortError"})));
    calls.push(call);
  });
  const hooks = {
    cursor: t => events.push(["cursor", t]), loading: b => events.push(["loading", b]),
    state: s => events.push(["state", s]), failed: () => events.push(["failed"]),
  };
  return {transport: createReplayTransport({fetch, timeline, hooks}), calls, events};
}
const tick = () => new Promise(resolve => setImmediate(resolve));

test("busca limita o instante, avisa o cursor e entrega o estado", async () => {
  const {transport, calls, events} = setup();
  const done = transport.seek(99);
  assert.equal(calls[0].url, "/api/state?t=10");
  calls[0].resolve({t: 10});
  assert.deepEqual(await done, {t: 10});
  assert.deepEqual(events, [["cursor", 10], ["loading", true], ["state", {t: 10}], ["loading", false]]);
  assert.equal(transport.generation, 1);
  assert.equal(transport.cursor, 10);
});

test("busca nova aborta a anterior e só a última escreve", async () => {
  const {transport, calls, events} = setup();
  const first = transport.seek(1), second = transport.seek(2);
  assert.equal(calls[0].signal.aborted, true);
  assert.equal(await first, undefined);
  calls[1].resolve({t: 2});
  await second;
  assert.deepEqual(events.filter(e => e[0] === "state" || e[0] === "loading"),
    [["loading", true], ["loading", true], ["state", {t: 2}], ["loading", false]]);
});

test("resposta recebida de busca superada é descartada", async () => {
  const {transport, calls, events} = setup();
  const first = transport.seek(1);
  calls[0].resolve({t: 1});
  const second = transport.seek(2);
  assert.equal(await first, undefined);
  assert.equal(events.some(e => e[0] === "state"), false);
  calls[1].resolve({t: 2});
  assert.deepEqual(await second, {t: 2});
});

test("supersede invalida a busca em curso sem iniciar outra", async () => {
  const {transport, calls, events} = setup();
  const pending = transport.seek(3);
  transport.supersede(4);
  assert.equal(calls[0].signal.aborted, true);
  assert.equal(await pending, undefined);
  assert.equal(transport.generation, 2);
  assert.equal(transport.cursor, 4);
  assert.deepEqual(events.at(-1), ["cursor", 4]);
  assert.equal(events.some(e => e[0] === "loading" && e[1] === false), false);
});

test("resposta não ok chama failed uma vez e libera o carregamento", async () => {
  const {transport, calls, events} = setup();
  const done = transport.seek(1);
  calls[0].respond({ok: false});
  assert.equal(await done, undefined);
  assert.deepEqual(events.filter(e => e[0] === "failed" || e[0] === "loading"), [["loading", true], ["failed"], ["loading", false]]);
});

test("cursor é gravável para a reprodução reiniciar do começo", () => {
  const {transport} = setup();
  transport.cursor = 7;
  assert.equal(transport.cursor, 7);
});
