"use strict";

// A URL fragment never reaches the server. Select its panel before first paint,
// while the larger scripts are still loading. CSS :target covers scriptless use.
(function () {
  function select() {
    const key = location.hash.slice(1);
    document.documentElement.dataset.entry = ["partial", "refusal", "ask"].includes(key) ? key : "full";
  }
  select();
  window.addEventListener("hashchange", select);

  // Deferred scripts finish before DOMContentLoaded. A failed client must not
  // leave the read-only preview looking like a service check in progress.
  document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("ask-form");
    if (!document.body.hasAttribute("data-service") || form.dataset.ready) return;
    form.hidden = document.getElementById("ask-notice").hidden = true;
    document.getElementById("live-mode").textContent =
      "Форма не загрузилась. Обновите страницу или посмотрите записи.";
  });
})();
