// Shared global MPC step. The scheduled track spans 800 bins, the two drift plots 640 samples.
(() => {
  const source = document.getElementById("stream-trace");
  if (!source) return;
  const trace = JSON.parse(source.textContent);
  const { episodes, events, count, cooldown, budget, labels, steps } = trace;
  const charts = [];
  let step = events[0];

  function setStep(value, active) {
    step = Math.max(0, Math.min(count - 1, Math.round(value)));
    const ep = episodes.filter(start => start <= step).length;
    const first = episodes[ep - 1], last = (episodes[ep] ?? count) - 1;
    const previous = events.filter(e => e <= step).pop();
    const condition = labels[Math.floor(step / steps) % labels.length];
    const [kl, cv] = trace.series[step];
    const status = previous === step
      ? "Restoration " + (events.indexOf(step) + 1) + " of " + events.length
      : step - previous < cooldown ? "Cooldown until step " + (previous + cooldown)
        : "No restoration";
    for (const chart of charts) {
      const { figure, clock, range, get, markers } = chart;
      get("readout").setAttribute("aria-live", figure === active ? "polite" : "off");
      const x = clock ? (step + 0.5) / budget : step / (count - 1);
      figure.style.setProperty("--stream-pos", 100 * x + "%");
      range.value = step;
      get("global").textContent = step;
      get("phase").textContent = condition + (clock ? " · Cycle " + (1 + Math.floor(step / (steps * labels.length))) : "");
      get("episode").textContent = "Episode " + ep;
      if (clock) {
        get("step").textContent = "Local step " + (step - first + 1) + " / " + (last - first + 1);
        get("span").textContent = "Steps " + first + "–" + last;
      } else {
        get("values").textContent = "KL " + kl.toFixed(2) + " · CV " + cv.toFixed(3);
        get("status").textContent = status;
        chart.dots.forEach((dot, i) => {
          dot.hidden = false;
          dot.style.top = 100 * (1 - trace.series[step][i] / trace.ranges[i]) + "%";
        });
      }
      const reading = Array.from(get("readout").children, e => e.textContent).join(", ");
      range.setAttribute("aria-valuetext", step + ", " + reading);
      get("prev").disabled = markers[0] >= (clock ? first : step);
      get("next").disabled = markers[markers.length - 1] <= step;
    }
  }

  for (const figure of document.querySelectorAll(".stream-figure")) {
    const get = key => figure.querySelector(".stream-" + key);
    const clock = figure.classList.contains("stream-clock");
    const markers = clock ? episodes : events;
    const range = figure.querySelector('input[type="range"]');
    const noun = clock ? "episode" : "event";
    const dots = figure.querySelectorAll(".stream-dot");
    charts.push({figure, get, clock, range, markers, dots});
    get("prev").textContent = "← Prev. " + noun;
    get("next").textContent = "Next " + noun + " →";
    get("prev").addEventListener("click", () => {
      const prior = markers.filter(e => clock ? e <= step : e < step);
      setStep(prior[prior.length - (clock ? 2 : 1)] ?? 0, figure);
    });
    get("next").addEventListener("click", () => setStep(markers.find(e => e > step) ?? count - 1, figure));
    range.addEventListener("input", () => setStep(+range.value));
    get("readout").setAttribute("aria-atomic", "true");

    for (const track of figure.querySelectorAll(".stream-band,.stream-plot,.stream-events")) {
      const select = e => {
        const rect = track.getBoundingClientRect();
        const x = (e.clientX - rect.left) / rect.width;
        setStep(clock ? Math.floor(x * budget) : x * (count - 1), figure);
      };
      track.addEventListener("pointerdown", e => {
        if (!e.isPrimary || e.button !== 0) return;
        track.setPointerCapture(e.pointerId);
        select(e);
      });
      track.addEventListener("pointermove", e => {
        if (track.hasPointerCapture(e.pointerId)) select(e);
      });
    }
    get("controls").hidden = false;
    get("interactive").hidden = false;
    figure.classList.add("stream-live");
  }
  setStep(step);
})();
