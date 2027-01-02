// The two chats with the model (model.js), the panel in the home page's hero and the page at /try/. They start again each
// time instant navigation opens their page, and a story that's being written stops when the reader leaves it.
(() => {
  const { MODELS, instruction, promptOf, stats, words, write } = window.mvGPT;

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  };

  // The panel shows the instruction as the model reads it, then the story.
  const talk = (root, signal) => {
    const form = root.querySelector("form");
    const log = root.querySelector(".docs-talk-log");
    const state = root.querySelector("[data-state]");
    const input = form.querySelector("input[name=prompt]");
    const key = form.querySelector("label.docs-talk-key");
    const button = form.querySelector("button");
    const featureLine = form.querySelector(".docs-talk-features");
    let asked = false;

    const chosen = () => root.querySelector(".docs-talk-models input:checked").value;
    const idle = () => `${MODELS[chosen()].revision}, 8-bit, in your browser`;
    // The label follows the text and the model, and says what the model will be given.
    const label = () => {
      if (!MODELS[chosen()].instructions) return "Begin:";
      return words(input.value) ? "Words:" : "Summary:";
    };
    const follow = () => {
      const { instructions } = MODELS[chosen()];
      featureLine.hidden = !instructions;
      input.placeholder = instructions ? "A dog makes a new friend at the park." : "Once upon a time, a little fox";
      // The saved story follows the model until the reader has asked for one.
      if (!asked) for (const story of log.querySelectorAll("[data-saved]")) story.hidden = story.dataset.saved !== chosen();
      for (const note of root.querySelectorAll("[data-model]")) note.hidden = note.dataset.model !== chosen();
      key.textContent = label();
      if (!button.disabled) state.textContent = idle();
    };
    input.addEventListener("input", () => (key.textContent = label()));
    for (const radio of root.querySelectorAll(".docs-talk-models input")) radio.addEventListener("change", follow);

    const entry = (lines, given) => {
      const item = el("li");
      const story = el("p", "docs-story docs-writing");
      if (lines) {
        const sent = el("div", "docs-talk-sent");
        for (const [name, value] of lines) {
          const line = el("span");
          line.append(el("b", "", `${name}:`), value ? ` ${value}` : "");
          sent.append(line);
        }
        item.append(sent);
      } else {
        story.append(el("span", "docs-given", given));
      }
      const more = el("span");
      story.append(more);
      const meta = el("p", "docs-talk-meta");
      item.append(story, meta);
      log.append(item);
      log.scrollTop = log.scrollHeight;
      return { story, more, meta };
    };

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const text = input.value.trim();
      if (!text || button.disabled) return;
      asked = true;
      const name = chosen();
      let prompt = text;
      let shown;
      if (MODELS[name].instructions) {
        const features = [...form.querySelectorAll(".docs-talk-features input:checked")].map((box) => box.value);
        const lines = instruction(text, features);
        prompt = promptOf(lines);
        shown = entry(lines);
      } else {
        shown = entry(null, text);
      }
      input.value = "";
      key.textContent = label();
      button.disabled = true;
      try {
        const result = await write(name, prompt, {
          signal,
          onStatus: (status) => {
            shown.meta.textContent = status;
            if (!status) state.textContent = "writing…";
          },
          onText: (story) => {
            shown.more.textContent = story;
            log.scrollTop = log.scrollHeight;
          },
        });
        shown.meta.textContent = stats(result);
      } catch (error) {
        shown.meta.textContent = `something went wrong: ${error.message}`;
        shown.meta.classList.add("docs-error");
      }
      shown.story.classList.remove("docs-writing");
      state.textContent = idle();
      button.disabled = false;
      if (!signal.aborted) input.focus({ preventScroll: true });
    });
    follow(); // a reload keeps the model that was picked
  };

  const chat = (root, signal) => {
    const scroller = root.querySelector(".docs-chat-scroller");
    const empty = root.querySelector(".docs-chat-empty");
    const log = root.querySelector(".docs-chat-log");
    const form = root.querySelector("form");
    const input = form.querySelector("textarea");
    const send = form.querySelector(".docs-chat-send");
    const stop = form.querySelector(".docs-chat-stop");
    const featureLine = form.querySelector(".docs-chat-features");
    const featureBoxes = [...featureLine.querySelectorAll("input")];
    const picked = root.querySelector(".docs-chat-picked");
    const menu = root.querySelector(".docs-chat-menu");
    let busy = null;

    const chosen = () => menu.querySelector("input:checked");
    const instructions = () => MODELS[chosen().value].instructions;

    // The menu opens from the button, and closes on a choice, Escape or a click elsewhere.
    const openMenu = (open) => {
      menu.hidden = !open;
      picked.setAttribute("aria-expanded", String(open));
    };
    picked.addEventListener("click", () => openMenu(menu.hidden));
    document.addEventListener(
      "click",
      (event) => {
        if (!menu.hidden && !event.target.closest(".docs-chat-picker")) openMenu(false);
      },
      { signal },
    );
    root.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !menu.hidden) {
        openMenu(false);
        picked.focus();
      }
    });
    // The ideas, the note, the placeholder and the features follow the model.
    const follow = () => {
      const model = chosen();
      root.querySelector("[data-picked]").textContent = model.dataset.name;
      for (const part of root.querySelectorAll("[data-model]")) part.hidden = part.dataset.model !== model.value;
      featureLine.hidden = !instructions();
      input.placeholder = instructions() ? "Ask for a story, with a summary or a few words like sun, kite, brave" : "Begin a story…";
    };
    for (const radio of menu.querySelectorAll("input")) {
      radio.addEventListener("change", () => {
        follow();
        input.focus();
      });
      // The arrow keys change the choice with the menu open, and a click closes it.
      radio.addEventListener("click", (event) => event.detail && openMenu(false));
    }

    // The box grows with the text, up to a few lines. Enter sends, and Shift with Enter starts a new line.
    const fit = () => {
      input.style.height = "auto";
      input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
      send.disabled = !input.value.trim() || !!busy;
    };
    input.addEventListener("input", fit);
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        form.requestSubmit();
      }
    });

    // Follows the story down, unless the reader has scrolled up.
    const down = (force) => {
      if (force || scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80) scroller.scrollTop = scroller.scrollHeight;
    };

    const said = (text, features) => {
      const item = el("li", "docs-chat-mine");
      const bubble = el("div", "docs-chat-bubble", text);
      if (features.length) {
        const tags = el("span", "docs-chat-asked");
        for (const box of featureBoxes.filter((b) => features.includes(b.value))) tags.append(el("span", "", box.nextElementSibling.textContent));
        bubble.append(tags);
      }
      item.append(bubble);
      log.append(item);
    };

    // The model's name and story, then the time it took, a button to copy it, another go and, for the fine-tuned model, the
    // prompt as it read it.
    const answer = (name, prompt, given) => {
      const item = el("li");
      const who = el("div", "docs-chat-who");
      who.append(el("span", "docs-chat-avatar", "{ }"), chosen().dataset.name);
      const story = el("p", "docs-story");
      if (given) story.append(el("span", "docs-given", given));
      const more = el("span");
      story.append(more);
      const status = el("p", "docs-chat-status");
      const foot = el("div", "docs-chat-foot");
      const meta = el("span", "docs-chat-meta");
      const act = (text, does) => {
        const button = el("button", "", text);
        button.type = "button";
        button.addEventListener("click", () => does(button));
        return button;
      };
      const copy = act("Copy", async () => {
        try {
          await navigator.clipboard.writeText(story.textContent);
          copy.textContent = "Copied";
        } catch {
          getSelection()?.selectAllChildren(story); // Without access to the clipboard, the story is ready for the keyboard.
          return;
        }
        setTimeout(() => (copy.textContent = "Copy"), 1500);
      });
      const shown = { name, prompt, story, more, status, meta, foot };
      foot.append(meta, copy, act("Again", () => run(shown)));
      if (MODELS[name].instructions) {
        const read = el("pre", "", prompt);
        read.hidden = true;
        const toggle = act("Prompt", () => {
          read.hidden = !read.hidden;
          toggle.setAttribute("aria-expanded", String(!read.hidden));
        });
        toggle.setAttribute("aria-expanded", "false");
        foot.append(toggle, read);
      }
      item.append(who, status, story, foot);
      log.append(item);
      return shown;
    };

    const run = async (shown) => {
      if (busy) return;
      const mine = (busy = new AbortController());
      shown.more.textContent = "";
      shown.meta.textContent = "";
      shown.meta.classList.remove("docs-error");
      shown.story.classList.add("docs-writing");
      shown.foot.hidden = true;
      send.hidden = true;
      stop.hidden = false;
      fit();
      down(true);
      try {
        const result = await write(shown.name, shown.prompt, {
          signal: AbortSignal.any([mine.signal, signal]),
          onStatus: (status) => {
            shown.status.textContent = status;
            shown.status.hidden = !status;
          },
          onText: (text) => {
            shown.more.textContent = text;
            down();
          },
        });
        shown.meta.textContent = stats(result) + (mine.signal.aborted ? ", stopped" : "");
      } catch (error) {
        shown.status.hidden = true;
        shown.meta.textContent = `Something went wrong: ${error.message}`;
        shown.meta.classList.add("docs-error");
      }
      shown.story.classList.remove("docs-writing");
      shown.foot.hidden = false;
      busy = null;
      send.hidden = false;
      stop.hidden = true;
      fit();
      down();
      if (!signal.aborted) input.focus();
    };

    const ask = (text, asked) => {
      const name = chosen().value;
      const features = instructions() ? asked : [];
      empty.hidden = true;
      said(text, features);
      if (instructions()) run(answer(name, promptOf(instruction(text, features))));
      else run(answer(name, text, text));
    };

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const text = input.value.trim();
      if (!text || busy) return;
      const features = featureBoxes.filter((box) => box.checked).map((box) => box.value);
      input.value = "";
      for (const box of featureBoxes) box.checked = false;
      fit();
      ask(text, features);
    });
    stop.addEventListener("click", () => busy?.abort());
    for (const idea of root.querySelectorAll(".docs-chat-ideas button")) {
      idea.addEventListener("click", () => {
        if (!busy) ask(idea.dataset.prompt, idea.dataset.features ? idea.dataset.features.split(",") : []);
      });
    }
    root.querySelector(".docs-chat-fresh").addEventListener("click", () => {
      busy?.abort();
      log.replaceChildren();
      empty.hidden = false;
      input.focus();
    });

    follow();
    fit();
    input.focus();
  };

  let page = new AbortController();
  document$.subscribe(() => {
    page.abort();
    page = new AbortController();
    const panel = document.querySelector("[data-talk]");
    const full = document.querySelector("[data-chat]");
    if (panel) talk(panel, page.signal);
    if (full) chat(full, page.signal);
  });
})();
