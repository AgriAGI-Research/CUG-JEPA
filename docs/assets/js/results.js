(() => {
  function setup() {
    const menu = document.getElementById("res-method");
    if (!menu) return;
    const group = menu.closest(".res-group");
    const rows = group.querySelectorAll(".res-shape tbody tr");
    function highlight() {
      for (const row of rows) {
        row.classList.toggle("res-active", row.dataset.method === menu.value);
      }
    }
    menu.addEventListener("change", highlight);
    window.addEventListener("pageshow", highlight);
    highlight();
    menu.closest(".res-select").hidden = false;
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", setup, {once: true});
  } else {
    setup();
  }
})();
