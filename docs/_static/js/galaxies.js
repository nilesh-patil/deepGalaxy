// The galaxy viewer of the front page: votes of the volunteers and the answers of three models, from galaxies.json.
(() => {
  const root = document.getElementById("gz-viewer");
  if (!root) return;
  const base = root.dataset.files;
  const words = {
    "smooth-or-featured": "Smooth, or with features?", "disk-edge-on": "A disk seen edge-on?",
    "has-spiral-arms": "Spiral arms?", "bar": "A bar through the centre?", "bulge-size": "How big is the bulge?",
    "something-odd": "Anything odd?", "how-rounded": "How rounded?", "bulge-shape": "Shape of the bulge?",
    "spiral-winding": "How tightly wound?", "spiral-arm-count": "How many arms?",
    "featured-or-disk": "features or disk", "just-noticeable": "just noticeable", "in-between": "in between",
    "no-bulge": "no bulge", "more-than-4": "more than 4", "cant-tell": "can't tell",
  };
  const say = (key) => words[key] || key;
  const make = (tag, cls, text) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
  };
  const percent = (v) => `${Math.round(v * 100)}%`;

  fetch(base + "galaxies.json").then((r) => r.json()).then((table) => {
    const starts = {};
    let n = 0;
    for (const [q, answers] of Object.entries(table.questions)) { starts[q] = n; n += answers.length; }

    const picks = root.querySelector(".gz-picks");
    const detail = root.querySelector(".gz-detail");
    const buttons = [];

    const show = (i) => {
      const g = table.galaxies[i];
      buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
      detail.replaceChildren();

      const head = make("div", "gz-head");
      const picture = make("img");
      picture.src = base + g.image;
      picture.alt = `Galaxy drawn from the shape "${g.shape}"`;
      picture.width = picture.height = 176;
      const text = make("div");
      text.append(make("p", "gz-shape", g.shape));
      text.append(make("p", "gz-from", `One of three drawn at random from ${g.galaxies_of_this_shape.toLocaleString("en")} ` +
        `test galaxies of this shape. ${g.votes["smooth-or-featured"]} volunteers looked at it.`));
      const legend = make("ul", "gz-legend");
      legend.append(make("li", "gz-key-votes", "volunteers"));
      table.models.forEach((m, k) => legend.append(make("li", `gz-key-${k}`, m)));
      text.append(legend);
      head.append(picture, text);
      detail.append(head);

      const questions = make("div", "gz-questions");
      const asked = Object.keys(table.questions).filter((q) => g.votes[q] >= g.votes["smooth-or-featured"] / 2);
      for (const q of asked) {
        const block = make("section");
        const title = make("h3", "", say(q));
        title.append(make("span", "", `${g.votes[q]} votes`));
        block.append(title);
        table.questions[q].forEach((answer, a) => {
          const at = starts[q] + a;
          const row = make("div", "gz-row");
          const votes = g.volunteers[at] || 0;
          row.append(make("span", "gz-answer", say(answer)));
          const track = make("span", "gz-track");
          const bar = make("span", "gz-bar");
          bar.style.width = percent(votes);
          track.append(bar);
          const spoken = [`${say(answer)}: volunteers ${percent(votes)}`];
          g.models.forEach((values, k) => {
            if (values[at] === null) { spoken.push(`${table.models[k]} gave no number`); return; }
            const dot = make("span", `gz-dot gz-dot-${k}`);
            dot.style.left = percent(Math.min(1, Math.max(0, values[at])));
            dot.title = `${table.models[k]}: ${percent(values[at])}`;
            track.append(dot);
            spoken.push(`${table.models[k]} ${percent(values[at])}`);
          });
          track.setAttribute("role", "img");
          track.setAttribute("aria-label", spoken.join(", "));
          row.append(track, make("span", "gz-value", percent(votes)));
          block.append(row);
        });
        questions.append(block);
      }
      detail.append(questions);
    };

    table.galaxies.forEach((g, i) => {
      const b = make("button");
      b.type = "button";
      const im = make("img");
      im.src = base + g.image;
      im.alt = "";
      im.loading = "lazy";
      b.append(im);
      b.setAttribute("aria-label", `${g.shape}, galaxy ${(i % 3) + 1} of 3`);
      b.title = g.shape;
      b.addEventListener("click", () => show(i));
      buttons.push(b);
      picks.append(b);
    });
    root.classList.add("gz-ready");
    show(15);
  });
})();
