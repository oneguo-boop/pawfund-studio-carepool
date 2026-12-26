/* PawFund Drop-In CarePool Widget (<4 KB, zero dependencies, Shadow DOM isolated)
 * Drop onto any shelter or adoption listing page:
 *   <div data-pawfund-widget data-pet-name="Milo" data-slow-prob="0.62" data-care-gap-myr="480"></div>
 *   <script src="/pawfund-widget.js" defer></script>
 */
(function () {
  function mountAll() {
    var nodes = document.querySelectorAll("[data-pawfund-widget]");
    nodes.forEach(function (el) {
      if (el.dataset.pawfundMounted) return;
      el.dataset.pawfundMounted = "1";
      var name = el.dataset.petName || "Rescue Pet";
      var slowProb = Math.min(0.99, Math.max(0.01, parseFloat(el.dataset.slowProb || "0.45")));
      var goal = Math.max(50, parseInt(el.dataset.careGapMyr || "320", 10));
      var raised = Math.round(goal * 0.32);

      var root = el.attachShadow({ mode: "open" });
      function render() {
        var pct = Math.min(100, Math.round((raised / goal) * 100));
        root.innerHTML =
          "<style>" +
          ".card{font-family:system-ui,-apple-system,sans-serif;border:2px solid #1b433233;border-radius:14px;padding:14px;background:linear-gradient(135deg,#f4faf6,#fff8f4);color:#1c241e;max-width:480px}" +
          ".top{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:12px}" +
          ".tag{background:#1b4332;color:#fff;padding:2px 8px;border-radius:6px;font-weight:700;font-size:10px}" +
          ".risk{color:#b54c26;font-weight:700}" +
          ".bar{height:8px;background:#dce6df;border-radius:99px;overflow:hidden;margin:8px 0}" +
          ".fill{height:100%;background:#1b4332;width:" + pct + "%;transition:width .25s}" +
          ".btns{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}" +
          "button{border:0;background:#1b4332;color:#fff;padding:6px 12px;border-radius:9px;font-size:12px;font-weight:600;cursor:pointer}" +
          "button:hover{background:#d96b43}" +
          ".note{font-size:11px;color:#4f5b52;margin-top:6px}" +
          "</style>" +
          "<div class='card'>" +
          "<div class='top'><span class='tag'>PawFund CarePool</span><span class='risk'>" + Math.round(slowProb * 100) + "% 100d+ wait risk</span></div>" +
          "<p style='font-size:12px;margin:8px 0 4px'>Help cover <b>" + name + "</b>'s food &amp; vet care (85% rescuer / 15% platform):</p>" +
          "<div style='display:flex;justify-content:space-between;font-size:11px'><b>RM " + raised + " raised</b><span>Goal RM " + goal + "</span></div>" +
          "<div class='bar'><div class='fill'></div></div>" +
          "<div class='btns'>" +
          "<button data-amt='10'>+ RM 10 Meal</button>" +
          "<button data-amt='25'>+ RM 25 Deworm</button>" +
          "<button data-amt='45'>+ RM 45 Vaccine</button>" +
          "</div>" +
          "<div class='note'>Simulated checkout demo • Zero server GPU cost</div>" +
          "</div>";
        root.querySelectorAll("button[data-amt]").forEach(function (btn) {
          btn.addEventListener("click", function () {
            raised += parseInt(btn.getAttribute("data-amt"), 10);
            render();
          });
        });
      }
      render();
    });
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountAll);
  } else {
    mountAll();
  }
})();
