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

import assert from "node:assert/strict";
import test from "node:test";

import {
  importHostedModel,
  orderedServices,
} from "../../packages/server/src/monailabel/server/static/model-import.js";

// The form for a hosted vision model expects no one provider: a server has the key of
// OpenAI, Anthropic or Google, of the NVIDIA gateway, of several or of none.

// The four services in the order the server lists them, with a key for the named ones.
const listed = (...withKey) =>
  [
    ["nvidia", "NVIDIA gateway", "NV_INFERENCE_API_KEY"],
    ["openai", "OpenAI", "OPENAI_API_KEY"],
    ["anthropic", "Anthropic (Claude)", "ANTHROPIC_API_KEY"],
    ["gemini", "Google (Gemini)", "GEMINI_API_KEY"],
  ].map(([id, name, token_env]) => ({
    id,
    name,
    token_env,
    configured: withKey.includes(id),
  }));
const ids = (services) => services.map((s) => s.id);

test("services with a key come first and the gateway is last without one", () => {
  assert.deepEqual(ids(orderedServices(listed())), [
    "openai",
    "anthropic",
    "gemini",
    "nvidia",
  ]);
  for (const only of ["openai", "anthropic", "gemini", "nvidia"])
    assert.equal(orderedServices(listed(only))[0].id, only);
  assert.deepEqual(ids(orderedServices(listed("gemini"))), [
    "gemini",
    "openai",
    "anthropic",
    "nvidia",
  ]);
  // Several keys keep the order the server lists them in.
  assert.deepEqual(ids(orderedServices(listed("openai", "nvidia"))), [
    "nvidia",
    "openai",
    "anthropic",
    "gemini",
  ]);
  // A service this page does not know stays in the list, after the known ones.
  const unknown = { id: "other", name: "Other", configured: false };
  assert.deepEqual(ids(orderedServices([unknown, ...listed()])).at(-1), "other");
});

// A page element that keeps what is written to it and the listeners it is given, so
// that choosing an option can be acted out without a browser.
function element() {
  const found = new Map();
  const listeners = {};
  const child = (selector) => {
    if (!found.has(selector)) found.set(selector, element());
    return found.get(selector);
  };
  return {
    innerHTML: "",
    textContent: "",
    value: "",
    isConnected: true,
    open: true,
    elements: new Proxy(
      {},
      { get: (_, name) => child(`[name="${String(name)}"]`) },
    ),
    querySelector: child,
    addEventListener: (name, listener) => (listeners[name] = listener),
    choose(value) {
      this.value = value;
      listeners.change?.();
    },
  };
}

// The form as the page opens it, for these services and, with `preset`, for a preset.
async function opened(t, services, preset = null) {
  const page = element();
  globalThis.document = page;
  t.after(() => delete globalThis.document);
  const asked = [];
  await importHostedModel(
    {
      state: { project: { id: "p" }, user: { is_admin: false }, credentials: [] },
      api: async (path) => {
        asked.push(path);
        return path.endsWith("/model-services") ? services : { models: [] };
      },
      modal() {},
      field: (_, name) => `<input name="${name}">`,
      selectField: (_, name, choices) =>
        `<select name="${name}">${choices}</select>`,
      escapeHTML: String,
      message() {},
    },
    "",
    preset,
  );
  const form = page.querySelector("#action-form");
  const root = form.querySelector("#hosted-import");
  return {
    asked,
    service: form.elements.service,
    options: [
      ...root
        .querySelector("#hosted-service")
        .innerHTML.matchAll(/<option value="([^"]*)"[^>]*>([^<]*)</g),
    ].map((m) => `${m[1]}=${m[2]}`),
    key: () => root.querySelector("#hosted-key").innerHTML,
    status: () => root.querySelector("#catalog-status").textContent,
  };
}

test("with no key the form opens on OpenAI and names NVIDIA only when chosen", async (t) => {
  const form = await opened(t, listed());
  assert.deepEqual(form.options, [
    "openai=OpenAI",
    "anthropic=Anthropic (Claude)",
    "gemini=Google (Gemini)",
    "nvidia=NVIDIA gateway",
  ]);
  assert.equal(form.service.value, "openai");
  assert.doesNotMatch(form.key(), /NVIDIA|nvidia/);
  assert.equal(
    form.status(),
    "Choose a key to load compatible annotation models.",
  );
  // Nothing was asked of a provider: the server has no key to ask with.
  assert.deepEqual(form.asked, ["/projects/p/model-services"]);

  form.service.choose("nvidia");
  assert.match(form.key(), /Open NVIDIA Inference Hub<\/a> to sign in/);
  form.service.choose("anthropic");
  assert.doesNotMatch(form.key(), /NVIDIA|nvidia/);
});

test("the form opens on the service whose key the server has", async (t) => {
  const form = await opened(t, listed("anthropic"));
  assert.deepEqual(form.options.slice(0, 2), [
    "anthropic=Anthropic (Claude) · Key configured",
    "openai=OpenAI",
  ]);
  assert.equal(form.service.value, "anthropic");
  assert.doesNotMatch(form.key(), /NVIDIA|nvidia/);
  // Its models are loaded at once with the server's key.
  assert.deepEqual(form.asked, [
    "/projects/p/model-services",
    "/projects/p/model-catalog",
  ]);
});

test("automatic selection names the gateway only where its key is set", async (t) => {
  const preset = { id: "m", name: "Claude Fable 5.2", version: 1, config: {} };
  const routes = (...withKey) =>
    listed(...withKey).filter((s) => ["nvidia", "anthropic"].includes(s.id));

  const direct = await opened(t, routes("anthropic"), preset);
  assert.deepEqual(direct.options, [
    "=Choose a provider",
    "automatic=Automatic · Latest compatible",
    "anthropic=Anthropic (Claude) · Key configured",
    "nvidia=NVIDIA gateway",
  ]);
  direct.service.choose("automatic");
  assert.equal(
    direct.status(),
    "Use the latest compatible release available to the server keys.",
  );

  const gateway = await opened(t, routes("nvidia", "anthropic"), preset);
  gateway.service.choose("automatic");
  assert.equal(
    gateway.status(),
    "Use the latest compatible release available to the server keys. NVIDIA is preferred for the same release.",
  );
});
