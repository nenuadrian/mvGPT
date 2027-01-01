// The home page's moving parts, which start again each time instant navigation comes back to the page. They are the tokens
// behind the hero, the ways to start and the deck of screens.
(() => {
  const still = matchMedia("(prefers-reduced-motion: reduce)");

  // Rows of tokens from the model's stories (docs/theme/stories.txt) drift behind the hero, and a few light up at a time,
  // as if the model had just picked them. They stay quiet behind [data-calm], where the text is.
  const field = (canvas, signal) => {
    const ROW = 30;
    const FONT = '400 14px "JetBrains Mono", Menlo, monospace';
    const GLOW = 1.8; // seconds
    const COLORS = {
      slate: { rest: "171 173 176", base: 0.07, lit: ["159 180 255", "168 230 237", "238 242 248"] },
      default: { rest: "86 92 105", base: 0.1, lit: ["68 88 184", "15 106 117", "18 21 28"] },
    };
    const words = canvas.dataset.words.split(" ");
    const host = canvas.parentElement;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let w = 0;
    let h = 0;
    let rows = [];
    let hits = [];
    let calm = null;
    let visible = true;
    let last = 0;
    let clock = 0;
    let nextHit = 0;

    // A row is a run of tokens from a random place in the stories, laid out once and repeated.
    const layout = () => {
      const dpr = Math.min(devicePixelRatio || 1, 2);
      w = canvas.clientWidth;
      h = canvas.clientHeight;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.font = FONT;
      const space = ctx.measureText(" ").width * 1.6;
      rows = [];
      for (let r = 0; r * ROW < h + ROW; r++) {
        const tokens = [];
        let x = 0;
        for (let i = Math.floor(Math.random() * words.length); x < w + 200; i++) {
          const text = words[i % words.length];
          const width = ctx.measureText(text).width;
          tokens.push({ text, x, width });
          x += width + space;
        }
        rows.push({ tokens, span: x, speed: (6 + Math.random() * 14) * (r % 2 ? -1 : 1), from: Math.random() * x });
      }
      hits = [];
      const box = host.querySelector("[data-calm]")?.getBoundingClientRect();
      const origin = canvas.getBoundingClientRect();
      calm = box ? new DOMRect(box.x - origin.x, box.y - origin.y, box.width, box.height) : null;
    };

    const shift = (row) => (((row.from + clock * row.speed) % row.span) + row.span) % row.span;
    const quiet = (x, y) => !!calm && x > calm.x - 40 && x < calm.right + 40 && y > calm.y - 20 && y < calm.bottom + 20;

    const spawn = () => {
      const r = Math.floor(Math.random() * rows.length);
      const y = r * ROW + ROW / 2;
      const by = shift(rows[r]);
      const seen = [];
      rows[r].tokens.forEach((token, i) => {
        for (const x of [token.x + by, token.x + by - rows[r].span]) if (x > 0 && x < w - 60 && !quiet(x, y)) seen.push(i);
      });
      if (seen.length) hits.push({ row: r, token: seen[Math.floor(Math.random() * seen.length)], born: clock, color: Math.floor(Math.random() * 3) });
    };

    const draw = () => {
      const color = COLORS[document.body.dataset.mdColorScheme] ?? COLORS.slate;
      ctx.clearRect(0, 0, w, h);
      ctx.font = FONT;
      ctx.textBaseline = "middle";
      const lit = new Map(hits.map((hit) => [`${hit.row}:${hit.token}`, hit]));
      rows.forEach((row, r) => {
        const by = shift(row);
        row.tokens.forEach((token, i) => {
          const hit = lit.get(`${r}:${i}`);
          const glow = hit ? Math.max(0, 1 - (clock - hit.born) / GLOW) ** 2 : 0;
          ctx.fillStyle = hit ? `rgb(${color.lit[hit.color]} / ${color.base + (0.85 - color.base) * glow})` : `rgb(${color.rest} / ${color.base})`;
          for (const x of [token.x + by, token.x + by - row.span]) {
            if (x + token.width > 0 && x < w) ctx.fillText(token.text, x, r * ROW + ROW / 2);
          }
        });
      });
      // The top and the bottom fade into the page.
      ctx.globalCompositeOperation = "destination-in";
      const edge = ctx.createLinearGradient(0, 0, 0, h);
      edge.addColorStop(0, "rgb(0 0 0 / 0)");
      edge.addColorStop(0.18, "rgb(0 0 0 / 1)");
      edge.addColorStop(0.82, "rgb(0 0 0 / 1)");
      edge.addColorStop(1, "rgb(0 0 0 / 0)");
      ctx.fillStyle = edge;
      ctx.fillRect(0, 0, w, h);
      if (calm) {
        const longest = Math.max(calm.width, calm.height);
        const r = longest * 0.75;
        ctx.globalCompositeOperation = "destination-out";
        ctx.save();
        ctx.translate(calm.x + calm.width / 2, calm.y + calm.height / 2);
        ctx.scale(calm.width / longest, calm.height / longest);
        const hush = ctx.createRadialGradient(0, 0, 0, 0, 0, r);
        hush.addColorStop(0, "rgb(0 0 0 / 0.9)");
        hush.addColorStop(0.65, "rgb(0 0 0 / 0.75)");
        hush.addColorStop(1, "rgb(0 0 0 / 0)");
        ctx.fillStyle = hush;
        ctx.fillRect(-r, -r, 2 * r, 2 * r);
        ctx.restore();
      }
      ctx.globalCompositeOperation = "source-over";
    };

    const tick = (now) => {
      if (signal.aborted) return;
      if (!visible || document.hidden) {
        last = 0;
        return;
      }
      if (last) clock += Math.min(now - last, 100) / 1000;
      last = now;
      while (clock >= nextHit) {
        spawn();
        nextHit = clock + 0.12 + Math.random() * 0.25;
      }
      hits = hits.filter((hit) => clock - hit.born < GLOW);
      draw();
      requestAnimationFrame(tick);
    };
    const start = () => {
      if (!still.matches && visible && !document.hidden && !last) requestAnimationFrame(tick);
    };
    // For less motion, one frame with a few tokens lit.
    const frame = () => {
      for (let k = 0; k < 14; k++) spawn();
      draw();
    };

    let timer = 0;
    const seen = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      start();
    });
    const resized = new ResizeObserver(() => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (signal.aborted || (canvas.clientWidth === w && canvas.clientHeight === h)) return;
        layout();
        if (still.matches) frame();
      }, 150);
    });
    const scheme = new MutationObserver(draw);
    document.fonts.load(FONT).finally(() => {
      if (signal.aborted) return;
      layout();
      if (still.matches) frame();
      seen.observe(canvas);
      resized.observe(canvas);
      scheme.observe(document.body, { attributeFilter: ["data-md-color-scheme"] });
      document.addEventListener("visibilitychange", start, { signal });
    });
    signal.addEventListener("abort", () => [seen, resized, scheme].forEach((observer) => observer.disconnect()));
  };

  // The ways to start, a tab each, and the button that copies a line.
  const ways = (start) => {
    const tabs = [...start.querySelectorAll("[role=tab]")];
    const panels = [...start.querySelectorAll("[role=tabpanel]")];
    const show = (to) => {
      tabs.forEach((tab, i) => {
        tab.setAttribute("aria-selected", String(i === to));
        tab.tabIndex = i === to ? 0 : -1;
        panels[i].toggleAttribute("data-open", i === to);
      });
    };
    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => show(i));
      tab.addEventListener("keydown", (event) => {
        const end = tabs.length - 1;
        const to = { ArrowRight: i === end ? 0 : i + 1, ArrowLeft: i === 0 ? end : i - 1, Home: 0, End: end }[event.key];
        if (to === undefined) return;
        event.preventDefault();
        show(to);
        tabs[to].focus();
      });
    });
    for (const button of start.querySelectorAll("[data-copy]")) {
      const code = button.parentElement.querySelector("code");
      button.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(code.textContent.trim());
        } catch {
          getSelection()?.selectAllChildren(code); // Without access to the clipboard, the line is ready for the keyboard.
          return;
        }
        button.dataset.copied = "";
        button.setAttribute("aria-label", "Copied");
        setTimeout(() => {
          delete button.dataset.copied;
          button.setAttribute("aria-label", "Copy");
        }, 1500);
      });
    }
  };

  // The screens, as a deck fanned on a shallow arc and round in a ring. It opens from one stack the first time it comes
  // into view, moves on after a few seconds, and holds still under the pointer, a finger or the keyboard.
  const screens = (deck, signal) => {
    const cards = [...deck.querySelectorAll(".docs-screen")];
    const n = cards.length;
    const dialog = document.querySelector(".docs-viewer");
    const wrap = (d) => d - n * Math.round(d / n);
    let position = 0; // The screen at the front, unbounded either way.
    let target = 0;
    let raf = 0;
    let last = 0;
    let front = -1;
    let drag = null;
    let velocity = 0;
    let draggedAt = 0;
    let quietUntil = 0;
    const held = { pointer: false, touch: false, keys: false };
    let seen = false;
    const later = () => (quietUntil = performance.now() + 6000);
    const index = () => ((Math.round(position) % n) + n) % n;
    const gap = () => cards[0].offsetWidth * (innerWidth <= 640 ? 0.6 : 0.62);

    const place = () => {
      cards.forEach((card, i) => {
        const k = wrap(i - position);
        const a = Math.abs(k);
        card.style.setProperty("--k", k.toFixed(4));
        card.style.setProperty("--a", a.toFixed(4));
        card.style.setProperty("--c", Math.max(0, 1 - a).toFixed(4));
        card.style.setProperty("--z", String(100 - Math.round(a * 10)));
        card.toggleAttribute("data-far", a > 3.2);
      });
      if (index() === front) return;
      front = index();
      cards.forEach((card, i) => {
        card.toggleAttribute("data-front", i === front);
        card.tabIndex = i === front ? 0 : -1;
      });
    };
    const frame = (now) => {
      const dt = Math.min(64, now - last);
      last = now;
      position += (target - position) * (1 - Math.exp(-dt / 140));
      if (Math.abs(target - position) < 0.0008) {
        position = target;
        raf = 0;
        place();
        return;
      }
      place();
      raf = requestAnimationFrame(frame);
    };
    const go = (to) => {
      target = Math.round(to);
      if (still.matches) {
        position = target;
        place();
      } else if (!raf) {
        last = performance.now();
        raf = requestAnimationFrame(frame);
      }
    };
    const halt = () => {
      cancelAnimationFrame(raf);
      raf = 0;
    };

    // The front screen, bigger, with the arrows going round them all.
    let zoomed = 0;
    const show = (i) => {
      zoomed = (i + n) % n;
      const { caption, episode } = cards[zoomed].dataset;
      const image = dialog.querySelector("img");
      image.src = cards[zoomed].querySelector("img").src;
      image.alt = caption;
      dialog.querySelector("figcaption span").textContent = caption;
      const from = dialog.querySelector(".docs-from");
      from.href = `${dialog.dataset.website}${episode}/`;
      from.textContent = `From episode ${Number(episode.slice(2, 5))}`;
    };
    dialog.querySelector("[data-before]").addEventListener("click", () => show(zoomed - 1));
    dialog.querySelector("[data-after]").addEventListener("click", () => show(zoomed + 1));
    dialog.querySelector("[data-close]").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (event) => event.target === dialog && dialog.close());
    dialog.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") show(zoomed - 1);
      if (event.key === "ArrowRight") show(zoomed + 1);
    });
    dialog.addEventListener("close", () => {
      go(position + wrap(zoomed - position));
      cards[zoomed].focus({ preventScroll: true });
    });

    const timer = setInterval(() => {
      const busy = held.pointer || held.touch || held.keys || drag || dialog.open || deck.hasAttribute("data-stacked");
      if (seen && !still.matches && !busy && performance.now() > quietUntil) go(target + 1);
    }, 4200);

    // The deck follows a drag, and settles on the nearest screen, a little further after a flick.
    deck.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      halt();
      drag = { x: event.clientX, y: event.clientY, from: position, t: event.timeStamp, moved: false, id: event.pointerId };
      velocity = 0;
    });
    deck.addEventListener("pointermove", (event) => {
      if (!drag || event.pointerId !== drag.id) return;
      const dx = event.clientX - drag.x;
      const dy = event.clientY - drag.y;
      if (!drag.moved) {
        if (Math.abs(dx) < 6) return;
        if (Math.abs(dy) > Math.abs(dx)) {
          drag = null;
          go(position);
          return;
        }
        drag.moved = true;
        deck.setAttribute("data-dragging", "");
        deck.setPointerCapture(event.pointerId);
      }
      const next = drag.from - dx / gap();
      velocity = 0.8 * velocity + (0.2 * (next - position)) / Math.max(1, event.timeStamp - drag.t);
      drag.t = event.timeStamp;
      position = next;
      place();
    });
    const release = (event) => {
      if (!drag || event.pointerId !== drag.id) return;
      if (drag.moved) {
        draggedAt = performance.now();
        go(position + Math.max(-2, Math.min(2, velocity * 220)));
        later();
      } else {
        go(position);
      }
      deck.removeAttribute("data-dragging");
      drag = null;
    };
    deck.addEventListener("pointerup", release);
    deck.addEventListener("pointercancel", release);
    cards.forEach((card, i) =>
      card.addEventListener("click", () => {
        if (performance.now() - draggedAt < 300) return;
        if (i === index() && Math.abs(target - position) < 0.5) {
          show(i);
          dialog.showModal();
        } else {
          go(position + wrap(i - position));
          later();
        }
      }),
    );
    deck.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") go(target - 1);
      else if (event.key === "ArrowRight") go(target + 1);
      else return;
      event.preventDefault();
      later();
      cards[((target % n) + n) % n].focus({ preventScroll: true });
    });
    let wheel = 0;
    deck.addEventListener(
      "wheel",
      (event) => {
        if (Math.abs(event.deltaX) <= Math.abs(event.deltaY)) return;
        event.preventDefault();
        halt();
        position += event.deltaX / gap();
        place();
        later();
        clearTimeout(wheel);
        wheel = setTimeout(() => go(position), 140);
      },
      { passive: false },
    );
    deck.addEventListener("pointerenter", (event) => (held.pointer = event.pointerType === "mouse"));
    deck.addEventListener("pointerleave", () => (held.pointer = false));
    deck.addEventListener("touchstart", () => (held.touch = true), { passive: true });
    deck.addEventListener("touchend", () => {
      held.touch = false;
      later();
    });
    // A click focuses a screen as well, and would hold the deck for good, unlike the keyboard.
    deck.addEventListener("focusin", (event) => (held.keys = event.target.matches(":focus-visible")));
    deck.addEventListener("focusout", () => {
      if (held.keys) later();
      held.keys = false;
    });

    let ticking = false;
    const lift = () => {
      ticking = false;
      const box = deck.getBoundingClientRect();
      deck.style.setProperty("--lift", Math.max(0, Math.min(1, -box.top / Math.max(1, box.height * 0.7))).toFixed(4));
    };
    const observer = new IntersectionObserver(
      ([entry]) => {
        seen = entry.isIntersecting;
        if (seen) deck.removeAttribute("data-stacked");
      },
      { threshold: 0.25 },
    );
    observer.observe(deck);
    if (still.matches) deck.removeAttribute("data-stacked");
    addEventListener(
      "scroll",
      () => {
        if (ticking || still.matches) return;
        ticking = true;
        requestAnimationFrame(lift);
      },
      { passive: true, signal },
    );
    signal.addEventListener("abort", () => {
      clearInterval(timer);
      observer.disconnect();
      halt();
    });
    place();
  };

  let page = new AbortController();
  document$.subscribe(() => {
    page.abort();
    page = new AbortController();
    const canvas = document.querySelector(".docs-field");
    const start = document.querySelector("[data-start]");
    const deck = document.querySelector("[data-deck]");
    if (canvas) field(canvas, page.signal);
    if (start) ways(start);
    if (deck) screens(deck, page.signal);
  });
})();
