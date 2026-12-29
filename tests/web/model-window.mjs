/*
Copyright (c) MONAI Consortium
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// The window that a model's card opens on Models: what it says of a model that was not
// trained here, and how the page keeps it open and current. The versions of a trained
// model are in model-versions.mjs.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { modelLibrary } from "../../packages/server/src/monailabel/server/static/model-library.js";
import {
  filterLabels,
  modelFamily,
  modelWindow,
} from "../../packages/server/src/monailabel/server/static/model-window.js";

const source = (name) =>
  readFileSync(
    new URL(
      `../../packages/server/src/monailabel/server/static/${name}`,
      import.meta.url,
    ),
    "utf8",
  );
const ORGANS = [
  "liver",
  "spleen",
  "pancreas",
  "right kidney",
  "left kidney",
  "aorta",
  "stomach",
  "gallbladder",
  "esophagus",
  "duodenum",
  "bladder",
  "colon",
  "small bowel",
  "left adrenal gland",
];
const model = (id, name, extra = {}) => ({
  id,
  name,
  provider: "http-mask",
  label_ids: [],
  config: {},
  version: 1,
  created_at: "2026-01-01T00:00:00Z",
  ...extra,
});
const hosted = (extra = {}) =>
  model("astra", "GPT-6.2 Astra", {
    provider: "openai-polygons",
    preset: "gpt-astra",
    read_only: true,
    connection_mode: "automatic",
    config: {
      url: "https://inference-api.nvidia.com/v1",
      model: "openai/openai/gpt-6.2-astra",
    },
    ...extra,
  });
function workspace(extra = {}) {
  return {
    modelsTab: "annotation",
    modelVersions: {},
    context: {},
    project: {
      id: "p",
      defaults: {},
      labels: [
        { id: 0, name: "Background" },
        { id: 1, name: "Spleen", color: "#3c7dd9" },
        { id: 2, name: "Liver" },
      ],
    },
    models: [
      model("vista", "VISTA3D", {
        provider: "vista3d",
        preset: "vista3d",
        read_only: true,
        label_ids: [0],
      }),
      model("total", "TotalSegmentator CT", {
        provider: "totalsegmentator-ct",
        preset: "totalsegmentator-ct",
        read_only: true,
      }),
      model("nn", "nnInteractive", {
        provider: "nninteractive",
        preset: "nninteractive",
        read_only: true,
        interaction: {
          volume_only: true,
          output_scopes: ["current_slice", "full"],
        },
      }),
      hosted(),
      model("service", "Mask service <b>", {
        label_ids: [1, 2],
        config: { url: "https://masks.example.org/v1/predict" },
      }),
      model("copy", "VISTA3D copy", {
        provider: "vista3d",
        learner_id: "copy-setup",
        parent_id: "vista",
        mode: "fine_tune",
        state_key: "copy",
        snapshot_id: "snapshot",
        inherit_targets: true,
        label_ids: [0, 1],
        unreviewed_training: true,
        training_groups: ["a", "b"],
      }),
    ],
    learners: [
      {
        id: "copy-setup",
        name: "VISTA3D copy",
        recipe: "vista3d",
        label_ids: [0, 1],
        config: {},
      },
    ],
    recipes: [
      {
        id: "vista3d",
        name: "VISTA3D",
        default_config: {},
        documentation_url: "https://docs.example.org/vista3d",
        supported_targets: ORGANS,
        target_class_ids: Object.fromEntries(
          ORGANS.map((name, index) => [name, index + 1]),
        ),
        target_colors: { liver: "#dd8452" },
      },
      {
        id: "totalsegmentator-ct",
        name: "TotalSegmentator CT",
        default_config: {},
        supported_targets: ORGANS,
      },
    ],
    jobs: [],
    modelSplits: [],
    evaluations: [],
    evaluationSets: [],
    evaluationVersions: [],
    assets: [],
    videos: [],
    unitsByAsset: new Map(),
    ...extra,
  };
}
const opened = (state, id, manage = true) =>
  modelWindow(state, modelFamily(state, id), manage);
const card = (state, id, manage = true) =>
  modelLibrary(
    state,
    () => manage,
    () => null,
  )
    .split('<article class="card"')
    .find((part) => part.includes(`data-model-id="${id}"`));
// One fact of the group About: what stands under its name.
const fact = (body, name) =>
  body.match(new RegExp(`<dt>${name}</dt><dd>(.*?)</dd>`, "s"))?.[1];
// The names of a long list as the window lists them: each with its class ID.
const catalog = (body) =>
  [
    ...body.matchAll(
      /<li data-label-name="([^"]*)"(?: data-class-id="([^"]*)")?>.*?<\/li>/g,
    ),
  ].map(([, name, classId]) => [name, classId]);

test("a pretrained model's window has its labels as a list to look through", () => {
  const state = workspace();
  const view = opened(state, "vista");
  assert.equal(view.key, "vista");
  assert.equal(view.title, "VISTA3D");
  assert.equal(view.kind, "Pretrained model · 3D CT · local");
  assert.ok(view.symbol.image);
  assert.match(
    view.symbol.html,
    /^<img src="\/static\/model-icons\/monai\.ico" alt=""/,
  );
  // Where it runs and what it is made of, with its terms.
  assert.equal(fact(view.body, "Provider"), "Local");
  assert.equal(
    fact(view.body, "Weights"),
    "Pinned shared weights · reused locally",
  );
  assert.equal(fact(view.body, "Model ID"), "<code>vista3d</code>");
  assert.equal(
    fact(view.body, "Documentation"),
    '<a href="https://docs.example.org/vista3d" target="_blank" rel="noopener noreferrer">Original model documentation ↗</a>',
  );
  assert.match(
    fact(view.body, "License"),
    /Weight license ↗<\/a>: noncommercial research\/evaluation only, including fine-tuned weights\.$/,
  );
  assert.equal(fact(view.body, "Connection"), undefined);
  assert.equal(fact(view.body, "Inference URL"), undefined);
  // Every name in the order of the alphabet, with its class ID and a field to find one.
  assert.match(
    view.body,
    /<section class="model-window-group catalog"><header><h3>Labels<span class="model-group-count" data-label-count>14<\/span><\/h3><p class="muted small">What the original bundle segments by default\.<\/p><label class="label-find">.*<input type="search" data-label-find placeholder="Find a label or class ID…" aria-label="Find a label" autocomplete="off"><\/label><\/header><div class="label-catalog" tabindex="0" role="group" aria-label="Supported labels">/s,
  );
  const names = catalog(view.body);
  assert.equal(names.length, 14);
  assert.deepEqual(names.slice(0, 3), [
    ["aorta", "6"],
    ["bladder", "11"],
    ["colon", "12"],
  ]);
  // A label of the project is listed in its own color, any other in its standard one.
  assert.match(view.body, /fill="#3c7dd9"[^>]*\/?>.*?Spleen|Spleen/s);
  assert.ok(view.body.includes('<span class="class-id">6</span>'));
  assert.ok(
    view.body.includes(
      '<p class="muted" data-no-label hidden>No matching labels</p>',
    ),
  );
  // It has no versions. It may be compared, and a manager may copy it.
  assert.doesNotMatch(view.body, /version-row|data-version-detail/);
  assert.match(view.body, /<h3>Held-out comparison<\/h3>/);
  assert.match(
    view.footer,
    /^<button type="button" class="secondary" data-action="derive-model" data-id="vista">.*Create project model <span aria-hidden="true">→<\/span>.*<\/button><span class="footer-note">Fine-tune a copy on this project’s reviewed masks<\/span><button type="button" class="primary" data-action="close-dialog">Done<\/button>$/,
  );
  // A model that numbers no classes has names only.
  const total = opened(state, "total");
  assert.equal(total.kind, "Pretrained model · 3D CT · 3 mm · local");
  assert.ok(total.body.includes('placeholder="Find a label…"'));
  assert.ok(!total.body.includes("class-id"));
  assert.ok(total.body.includes("What this annotation model segments."));
  assert.match(fact(total.body, "License"), /^Apache-2\.0 · /);
  // The list has not come yet: said so, with no list.
  const waiting = opened(workspace({ recipes: [] }), "vista").body;
  assert.ok(
    waiting.includes("The list of labels is loading. Refresh to try again."),
  );
  assert.doesNotMatch(waiting, /label-catalog|data-label-find/);
});

test("the field of a long list finds a label by its name or its class ID", () => {
  const { body } = opened(workspace(), "vista");
  const items = catalog(body).map(([name, classId]) => ({
    dataset: { labelName: name, classId },
    hidden: false,
  }));
  const find = { value: "" };
  const count = { textContent: "14" };
  const none = { hidden: true };
  const root = {
    querySelector: (selector) =>
      ({
        "[data-label-find]": find,
        ".catalog [data-label-count]": count,
        "[data-no-label]": none,
      })[selector],
    querySelectorAll: () => items,
  };
  const shown = () =>
    items.filter((item) => !item.hidden).map((item) => item.dataset.labelName);
  find.value = " Kidney ";
  filterLabels(root);
  assert.deepEqual(shown(), ["left kidney", "right kidney"]);
  assert.equal(count.textContent, "2 of 14");
  assert.equal(none.hidden, true);
  // A number is a class ID where the model numbers its classes: that class only.
  find.value = "1";
  filterLabels(root);
  assert.deepEqual(shown(), ["liver"]);
  assert.equal(count.textContent, "1 of 14");
  find.value = "zzz";
  filterLabels(root);
  assert.deepEqual(shown(), []);
  assert.equal(count.textContent, "0 of 14");
  assert.equal(none.hidden, false);
  find.value = "";
  filterLabels(root);
  assert.equal(shown().length, 14);
  assert.equal(count.textContent, "14");
  assert.equal(none.hidden, true);
  // A window without such a list has nothing to find in.
  filterLabels({ querySelector: () => null });
});

test("a hosted model's window says where it runs and that its prompt names the labels", () => {
  const state = workspace();
  const view = opened(state, "astra");
  assert.equal(view.title, "GPT-6.2 Astra");
  assert.equal(view.kind, "Vision-language model · 2D / selected slice");
  assert.equal(fact(view.body, "Provider"), "NVIDIA · openai/openai");
  assert.equal(fact(view.body, "Connection"), "Automatic");
  assert.equal(
    fact(view.body, "Model ID"),
    "<code>openai/openai/gpt-6.2-astra</code>",
  );
  assert.equal(
    fact(view.body, "Inference URL"),
    '<code class="model-endpoint">https://inference-api.nvidia.com/v1</code>',
  );
  // It has no weights of its own here and no fixed list of labels.
  assert.equal(fact(view.body, "Weights"), undefined);
  assert.match(
    view.body,
    /<h3>Labels<\/h3><\/header><p class="model-window-labels"><span class="badge[^"]*">Prompt-defined labels<\/span><\/p><p class="muted">Labels are defined in your annotation prompt\. Name them where masks are generated\.<\/p>/,
  );
  assert.doesNotMatch(view.body, /label-catalog|version-row/);
  // A manager may choose its provider, and the note says how it is chosen now.
  assert.match(
    view.footer,
    /^<button type="button" class="secondary" data-action="model-provider" data-id="astra">.*Change provider.*<\/button><span class="footer-note">Automatic selection uses a connected provider that offers this model<\/span>/,
  );
  const manual = workspace({
    models: [hosted({ connection_mode: "manual" })],
  });
  assert.equal(
    fact(opened(manual, "astra").body, "Connection"),
    "Selected for this project",
  );
  assert.ok(
    opened(manual, "astra").footer.includes(
      '<span class="footer-note">This project uses the provider that was selected for it</span>',
    ),
  );
  assert.ok(
    card(manual, "astra").includes(
      "Vision-language model · Provider: NVIDIA · openai/openai · Selected for this project",
    ),
  );
  // Whoever may not manage the project has no action, in the window or on the card.
  assert.equal(
    opened(state, "astra", false).footer,
    '<button type="button" class="primary" data-action="close-dialog">Done</button>',
  );
  assert.doesNotMatch(card(state, "astra", false), /model-provider/);
  assert.match(
    card(state, "astra", false),
    /data-action="model-window" data-id="astra"/,
  );
  // What automatic selection does for Gemini is said where Gemini is the model.
  const gemini = workspace({
    models: [
      hosted({ id: "gemini", name: "Gemini 4", preset: "gemini-flash" }),
    ],
  });
  assert.ok(
    opened(gemini, "gemini").body.includes(
      "For Gemini 4, automatic selection prefers Carbon when a connected provider offers it with image support.",
    ),
  );
  assert.ok(!view.body.includes("automatic selection prefers"));
});

test("an added model, an interactive model and a copy each have their place", () => {
  const state = workspace();
  // A service that was added: its address, the project's labels it segments, and the
  // two things a manager may do with it. No name of it is markup.
  const service = opened(state, "service");
  assert.equal(service.title, "Mask service <b>");
  assert.equal(service.kind, "Added to this project · 2D / 3D mask service");
  assert.equal(fact(service.body, "Provider"), "masks.example.org");
  assert.equal(
    fact(service.body, "Inference URL"),
    '<code class="model-endpoint">https://masks.example.org/v1/predict</code>',
  );
  assert.match(
    service.body,
    /<h3>Labels<span class="model-group-count" data-label-count>2<\/span><\/h3>.*Spleen.*Liver.*<p class="muted small">What this annotation model segments\.<\/p>/s,
  );
  assert.match(
    service.footer,
    /^<button type="button" class="secondary" data-action="rename-model" data-id="service">.*Rename.*<\/button><button type="button" class="secondary" data-action="delete-model" data-id="service">.*Delete.*<\/button><button type="button" class="primary" data-action="close-dialog">Done<\/button>$/,
  );
  assert.doesNotMatch(service.footer, /footer-note/);
  assert.ok(card(state, "service").includes("Mask service &lt;b&gt;"));
  assert.ok(
    card(state, "service").includes(
      'aria-label="Details of Mask service &lt;b&gt;">Details</button>',
    ),
  );
  // An interactive model takes prompts: no list, and nnInteractive is not compared.
  const nn = opened(state, "nn");
  assert.equal(nn.kind, "Pretrained model · 3D volume · local");
  assert.match(nn.body, /Box \/ point prompts/);
  assert.match(
    fact(nn.body, "License"),
    /Noncommercial use.*Downloads on first use\.$/,
  );
  assert.doesNotMatch(nn.body, /Held-out comparison|data-action="baseline"/);
  assert.equal(
    nn.footer,
    '<button type="button" class="primary" data-action="close-dialog">Done</button>',
  );
  // A copy of a model keeps its long list, says which of the project's labels it was
  // trained on, and that predictions nobody reviewed were among its training.
  const copy = opened(state, "copy");
  assert.equal(copy.kind, "Trained in this project · 3D CT · local");
  assert.equal(catalog(copy.body).length, 14);
  assert.match(
    copy.body,
    /<p class="muted small">Trained labels: .*Spleen.*<\/p>/,
  );
  assert.match(
    copy.body,
    /<h4>Version 1<\/h4><span class="badge[^"]*">Trained on unreviewed predictions<\/span>/,
  );
  assert.ok(
    copy.body.includes("<dt>How it began</dt><dd>Fine-tuned from VISTA3D</dd>"),
  );
  assert.match(card(state, "copy"), /Trained on unreviewed predictions/);
  // No word of the window is "structure", and nothing in it is styled in place.
  for (const id of ["vista", "total", "nn", "astra", "service", "copy"]) {
    const view = opened(state, id);
    assert.doesNotMatch(
      view.kind + view.body + view.footer,
      /structure|style=/i,
    );
  }
});

test("the page opens the window from the card, keeps it current and gives the focus back", () => {
  const app = source("app.js");
  // A click on the card outside a control opens it, as its Details button does.
  assert.match(
    app,
    /const card = event\.target\.closest\("\.model-grid article\[data-model-id\]"\);/,
  );
  assert.match(
    app,
    /!event\.target\.closest\("a, input, select, label, summary"\) &&\s+!String\(getSelection\(\)\)/,
  );
  assert.match(
    app,
    /if \(name === "model-window"\) return openModelWindow\(id\);/,
  );
  assert.match(
    app,
    /if \(name === "close-dialog"\) return \$\("#dialog"\)\.close\(\);/,
  );
  // A click beside the window closes it. One inside its box does not, wherever it
  // falls, and neither does the end of a selection that began in the window.
  assert.match(
    app,
    /else if \(windowKey && event\.target === \$\("#dialog"\) && outside\(event\)\)\n\s+\$\("#dialog"\)\.close\(\);/,
  );
  assert.match(
    app,
    /function outside\(event\) \{\n\s+const box = \$\("#dialog"\)\.getBoundingClientRect\(\);\n\s+return \(\n\s+!String\(getSelection\(\)\) &&/,
  );
  // Every time the page is drawn, an open window is drawn from the same state: it is
  // written again only when what it says changed.
  assert.match(
    app,
    /if \(html !== rendered\) replaceContent\(html\);\n\s+drawModelWindow\(\);/,
  );
  assert.match(
    app,
    /const view = modelWindow\(state, family, canManage\(\)\);\n\s+const drawn = JSON\.stringify\(view\);\n\s+if \(drawn === windowDrawn\) return;/,
  );
  // The model is gone, or the page is another one: the window closes.
  assert.match(
    app,
    /if \(!family \|\| state\.page !== "models"\) \{[^}]*if \(\$\("#dialog"\)\.open\) \$\("#dialog"\)\.close\(\);/,
  );
  // What a reader set in the window outlives its redrawing.
  for (const kept of [
    /top: form\.querySelector\("\.model-window-body"\)\?\.scrollTop,/,
    /list: form\.querySelector\("\.label-catalog"\)\?\.scrollTop,/,
    /find: form\.querySelector\("\[data-label-find\]"\)\?\.value,/,
    /find\.value = kept\.find;\n\s+filterLabels\(form\);/,
  ])
    assert.match(app, kept);
  // The window is no form to protect: the periodic update goes on behind it.
  assert.match(
    app,
    /function workspaceEditing\(\) \{\n\s+return \(\n\s+\(\$\("#dialog"\)\.open && !windowKey\) \|\|/,
  );
  // A form that the window hands over to is a plain dialog again.
  assert.match(
    app,
    /function modal\(title, html, submit, label = "Save"\) \{\n\s+plainDialog\(\);/,
  );
  // Closed, by Escape, its button or Done, it gives the focus back to its card.
  assert.match(
    app,
    /\[\.\.\.document\.querySelectorAll\('#content \[data-action="model-window"\]'\)\]\n\s+\.find\(\(button\) => modelFamily\(state, button\.dataset\.id\)\?\.key === opener\)\n\s+\?\.focus\(\);/,
  );
  // The heading has room for the model's sign and its kind, both hidden for any other
  // dialog, and the stylesheet stacks the window on a narrow screen.
  const page = source("index.html");
  assert.match(
    page,
    /<span\s+id="dialog-symbol"\s+class="model-symbol"\s+aria-hidden="true"\s+hidden\s*><\/span>/,
  );
  assert.ok(page.includes('<p id="dialog-kind" hidden></p>'));
  // It opens on its name, which takes the focus without being a control.
  assert.ok(page.includes('<h2 id="dialog-title" tabindex="-1"></h2>'));
  assert.match(
    app,
    /\$\("#dialog"\)\.showModal\(\);\n[^\n]*\n\s+\$\("#dialog-title"\)\.focus\(\);/,
  );
  const style = source("style.css");
  assert.match(style, /dialog\.model-window \{/);
  // A long list is bounded and scrolls inside the window.
  assert.match(
    style,
    /\.label-catalog \{[^}]*max-height: 232px;\n\s+overflow: auto;/,
  );
  // The dialog of the paged list of labels is gone with the card's Details.
  assert.doesNotMatch(app, /showModelTargets|"model-targets"/);
  assert.doesNotMatch(style, /target-catalog/);
});
