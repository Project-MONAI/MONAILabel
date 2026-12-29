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
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  followStartup,
  nextSteps,
  sameStep,
  showSteps,
} from "../../packages/server/src/monailabel/server/static/cvat-startup.js";

const file = (name) =>
  readFileSync(
    new URL(
      `../../packages/server/src/monailabel/server/static/${name}`,
      import.meta.url,
    ),
    "utf8",
  );

// What the server reports while a first launch downloads, starts and fills CVAT.
const FIRST_LAUNCH = [
  "Checking which of CVAT's images Docker already has.",
  "Downloading the CVAT server (image 1 of 2).",
  "Downloading the CVAT server (image 1 of 2): 3 of 23 layers downloaded.",
  "Downloading the CVAT server (image 1 of 2): 23 of 23 layers downloaded, 4 unpacked.",
  "Downloading CVAT's database (image 2 of 2).",
  "Downloading CVAT's database (image 2 of 2): 11 of 11 layers downloaded, 11 unpacked.",
  "Starting CVAT's services.",
  "Waiting for CVAT to prepare its database and start (0 s).",
  "Waiting for CVAT to prepare its database and start (21 s).",
  "Checking MONAI Label's account in CVAT.",
  "Downloading CVAT's browser interface (image 1 of 1).",
  "Unpacking CVAT's browser interface.",
  "Signing in to CVAT.",
  "Checking that CVAT is ready for work.",
  "Waiting for CVAT to finish starting: its permission service is not answering.",
  "Creating a CVAT task for this video revision.",
  "Copying the clip to CVAT.",
  "CVAT is decoding the original video frames.",
  "CVAT is decoding the original video frames: 40%.",
  "CVAT is decoding the original video frames: 100%.",
  "Loading this revision's tracks into the CVAT task.",
  "Opening the editor.",
];

test("a step keeps its place while its counters change", () => {
  assert.ok(
    sameStep(
      "Downloading the CVAT server (image 1 of 2).",
      "Downloading the CVAT server (image 1 of 2): 3 of 23 layers downloaded.",
    ),
  );
  assert.ok(
    sameStep(
      "Waiting for CVAT to prepare its database and start (0 s).",
      "Waiting for CVAT to prepare its database and start (121 s).",
    ),
  );
  assert.ok(
    sameStep(
      "CVAT is decoding the original video frames: 40%.",
      "CVAT is decoding the original video frames.",
    ),
  );
  assert.ok(
    !sameStep(
      "Downloading the CVAT server (image 1 of 2).",
      "Downloading CVAT's database (image 2 of 2).",
    ),
  );
  assert.ok(!sameStep("Starting CVAT's services.", "Signing in to CVAT."));
  const steps = FIRST_LAUNCH.reduce(nextSteps, []);
  assert.deepEqual(steps, [
    "Checking which of CVAT's images Docker already has.",
    "Downloading the CVAT server (image 1 of 2): 23 of 23 layers downloaded, 4 unpacked.",
    "Downloading CVAT's database (image 2 of 2): 11 of 11 layers downloaded, 11 unpacked.",
    "Starting CVAT's services.",
    "Waiting for CVAT to prepare its database and start (21 s).",
    "Checking MONAI Label's account in CVAT.",
    "Downloading CVAT's browser interface (image 1 of 1).",
    "Unpacking CVAT's browser interface.",
    "Signing in to CVAT.",
    "Checking that CVAT is ready for work.",
    "Waiting for CVAT to finish starting: its permission service is not answering.",
    "Creating a CVAT task for this video revision.",
    "Copying the clip to CVAT.",
    "CVAT is decoding the original video frames: 100%.",
    "Loading this revision's tracks into the CVAT task.",
    "Opening the editor.",
  ]);
  // A message read twice, or none, adds nothing.
  assert.deepEqual(nextSteps(steps, "Opening the editor."), steps);
  for (const nothing of [null, undefined, "", "  "])
    assert.equal(nextSteps(steps, nothing), steps);
});

// The loading page: as much of a document as the steps are written into.
function loadingPage() {
  const node = (tag) => ({
    tag,
    className: "",
    textContent: "",
    attributes: {},
    children: [],
    setAttribute(name, value) {
      this.attributes[name] = value;
    },
    replaceChildren(...nodes) {
      this.children = nodes;
    },
  });
  const added = [];
  const bar = { after: (...nodes) => added.push(...nodes) };
  const main = {
    querySelector: (selector) => (selector === "progress" ? bar : null),
    append: () => assert.fail("The steps belong below the bar."),
  };
  const page = {
    readyState: "complete",
    writes: 0,
    createElement: node,
    querySelector(selector) {
      if (selector === "main") return main;
      const name = selector.match(/^\[(data-viewer-steps?)\]$/)[1];
      return added.find((item) => name in item.attributes) ?? null;
    },
  };
  const read = () => {
    const list = page.querySelector("[data-viewer-steps]");
    return {
      steps: list?.children.map((item) => item.textContent) ?? [],
      current: list?.children
        .filter((item) => item.attributes["aria-current"] === "step")
        .map((item) => item.textContent),
      announced: page.querySelector("[data-viewer-step]")?.textContent,
    };
  };
  return { page, added, read };
}

test("the waiting tab lists the finished steps and marks the one that is running", () => {
  const { page, added, read } = loadingPage();
  showSteps(page, ["Starting CVAT's services."]);
  const [list, announced] = added;
  assert.equal(list.tag, "ol");
  assert.equal(list.className, "viewer-steps");
  assert.equal(list.attributes["aria-label"], "Start-up steps");
  assert.equal(announced.attributes.role, "status");
  assert.deepEqual(read(), {
    steps: ["Starting CVAT's services."],
    current: ["Starting CVAT's services."],
    announced: "Starting CVAT's services.",
  });
  const waiting = "Waiting for CVAT to prepare its database and start (2 s).";
  showSteps(page, ["Starting CVAT's services.", waiting]);
  assert.deepEqual(read(), {
    steps: ["Starting CVAT's services.", waiting],
    current: [waiting],
    announced: waiting,
  });
  // A counter changes what is shown, and is not read out again each second.
  const later = waiting.replace("2 s", "9 s");
  showSteps(page, ["Starting CVAT's services.", later]);
  assert.deepEqual(read(), {
    steps: ["Starting CVAT's services.", later],
    current: [later],
    announced: waiting,
  });
  // The list is made once.
  assert.equal(added.length, 2);
  // A page without the card is left alone.
  showSteps({ querySelector: () => null }, ["Starting CVAT's services."]);
});

test("the list has the marks the page shows, and only text is written into it", () => {
  const css = file("style.css");
  assert.match(css, /\.viewer-steps li::before \{\s*content: "✓ ";/);
  assert.match(
    css,
    /\.viewer-steps li\[aria-current\]::before \{\s*content: "▸ ";/,
  );
  // The message of a job is text of the server: it is never parsed as markup.
  const source = file("cvat-startup.js");
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write/.test(source));
  assert.match(
    file("viewer-launch.html"),
    /<main class="auth-card">[^]*<progress /,
  );
  // The workspace follows the job that prepares the editor into the reserved tab.
  assert.match(
    file("videos.js"),
    /followStartup\(\(\) => api\(`\/jobs\/\$\{job\.id\}`\), viewerTab\);/,
  );
});

// The tab the workspace reserves before it asks for the editor.
function reserved(href = "http://workspace.test/static/viewer-launch.html") {
  const view = loadingPage();
  const tab = {
    closed: false,
    location: { href, pathname: new URL(href).pathname },
    document: view.page,
  };
  return { tab, ...view };
}
const noWait = async () => {};

test("the steps of a launch are followed until the editor is ready", async () => {
  const { tab, read } = reserved();
  const jobs = [
    { status: "queued", progress_message: "" },
    ...FIRST_LAUNCH.slice(0, 9).map((progress_message) => ({
      status: "running",
      progress_message,
    })),
    { status: "succeeded", progress_message: "Opening the editor." },
    { status: "running", progress_message: "Never read." },
  ];
  const waits = [];
  const steps = await followStartup(
    async () => jobs.shift(),
    tab,
    async (ms) => waits.push(ms),
  );
  assert.deepEqual(steps, [
    "Waiting for the server to start this job.",
    "Checking which of CVAT's images Docker already has.",
    "Downloading the CVAT server (image 1 of 2): 23 of 23 layers downloaded, 4 unpacked.",
    "Downloading CVAT's database (image 2 of 2): 11 of 11 layers downloaded, 11 unpacked.",
    "Starting CVAT's services.",
    "Waiting for CVAT to prepare its database and start (21 s).",
    "Opening the editor.",
  ]);
  assert.deepEqual(read().steps, steps);
  assert.deepEqual(read().current, ["Opening the editor."]);
  // The job is not asked again once it has ended.
  assert.equal(jobs.length, 1);
  assert.ok(waits.length === 10 && waits.every((ms) => ms === 700));
});

test("a failed job leaves its steps, and its error to the workspace", async () => {
  const { tab, read } = reserved();
  const jobs = [
    { status: "running", progress_message: "Starting CVAT's services." },
    {
      status: "failed",
      progress_message:
        "CVAT setup failed. Check that Docker is running and can pull images.",
      error:
        "CVAT setup failed. Check that Docker is running and can pull images.",
    },
  ];
  const steps = await followStartup(async () => jobs.shift(), tab, noWait);
  assert.deepEqual(steps, ["Starting CVAT's services."]);
  assert.deepEqual(read().steps, steps);
});

test("only the reserved loading page is written into", async () => {
  // A tab that is closed, or shows the editor or another site, is left alone.
  for (const tab of [
    null,
    { closed: true },
    reserved("http://workspace.test/cvat/editor/e1").tab,
    {
      closed: false,
      get location() {
        throw new Error("Cross-origin page");
      },
    },
  ]) {
    const steps = await followStartup(
      () => assert.fail("The job is not read for a tab that is gone."),
      tab,
      noWait,
    );
    assert.deepEqual(steps, []);
  }
  // The tab is still opening: the job is read, nothing is written yet.
  const blank = reserved("about:blank");
  blank.tab.location = { href: "about:blank" };
  const jobs = [
    { status: "running", progress_message: "Starting CVAT's services." },
    { status: "running", progress_message: "Signing in to CVAT." },
  ];
  await followStartup(
    async () => {
      if (jobs.length === 1)
        blank.tab.location = {
          href: "http://workspace.test/static/viewer-launch.html",
          pathname: "/static/viewer-launch.html",
        };
      if (!jobs.length) blank.tab.closed = true;
      return jobs.shift() ?? { status: "running", progress_message: "" };
    },
    blank.tab,
    noWait,
  );
  assert.deepEqual(blank.read().steps, [
    "Starting CVAT's services.",
    "Signing in to CVAT.",
  ]);
  // The editor opened while the job was being read: its page is not touched.
  const moved = reserved();
  await followStartup(
    async () => {
      moved.tab.location = {
        href: "http://workspace.test/cvat/editor/e1",
        pathname: "/cvat/editor/e1",
      };
      moved.tab.document = {
        querySelector: () => assert.fail("The editor was written into."),
      };
      return { status: "running", progress_message: "Opening the editor." };
    },
    moved.tab,
    noWait,
  );
  assert.deepEqual(moved.read().steps, []);
});

test("a server that stops answering ends the list without an error", async () => {
  const { tab, read } = reserved();
  let reads = 0;
  const waits = [];
  const steps = await followStartup(
    async () => {
      reads += 1;
      if (reads === 2)
        return { status: "running", progress_message: "Signing in to CVAT." };
      throw new Error("Network error");
    },
    tab,
    async (ms) => waits.push(ms),
  );
  // One failure is forgiven by the next answer; five in a row end it.
  assert.equal(reads, 7);
  assert.deepEqual(steps, ["Signing in to CVAT."]);
  assert.deepEqual(read().steps, steps);
  assert.deepEqual(waits, [1000, 700, 1000, 1000, 1000, 1000, 1000]);
});
