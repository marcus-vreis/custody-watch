"use strict";

// Busca de estados do replay. Cada busca recebe uma geração; uma busca nova (ou a abertura da
// inspeção, via `supersede`) aborta a anterior e invalida qualquer resposta que ainda chegue.
// Os efeitos na tela ficam em `hooks`: {cursor(t), loading(bool), state(next), failed()}.

function createReplayTransport({fetch, timeline, hooks}) {
  let generation = 0, cursor = 0, controller;
  async function seek(t) {
    cursor = Math.max(timeline.start_s, Math.min(timeline.end_s, t));
    hooks.cursor(cursor);
    const ticket = ++generation;
    if (controller) controller.abort();
    controller = new AbortController();
    hooks.loading(true);
    try {
      const response = await fetch(`/api/state?t=${encodeURIComponent(cursor)}`, {signal: controller.signal});
      if (!response.ok) throw new Error("O servidor não retornou o estado do replay.");
      const next = await response.json();
      if (ticket !== generation) return;
      hooks.state(next);
      return next;
    } catch (error) {
      if (error.name === "AbortError" || ticket !== generation) return;
      hooks.failed();
    } finally {
      if (ticket === generation) hooks.loading(false);
    }
  }
  // Invalida buscas em curso sem iniciar outra e fixa o cursor (inspeção congelada).
  function supersede(t) {
    if (controller) controller.abort();
    ++generation; cursor = t;
    hooks.cursor(cursor);
  }
  return {
    seek, supersede,
    get generation() { return generation; },
    get cursor() { return cursor; },
    set cursor(value) { cursor = value; },
  };
}

if (typeof module !== "undefined") module.exports = {createReplayTransport};
