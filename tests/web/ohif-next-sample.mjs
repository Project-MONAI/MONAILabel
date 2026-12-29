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
  NOTHING_WAITING,
  launchPath,
  openNextSample,
  viewerAddress,
} from "../../packages/viewers/src/monailabel/viewers/resources/ohif/extension/src/next-sample.js";

const HERE =
  "https://label.test/ohif/monailabel?StudyInstanceUIDs=1.2.3&assetId=a1&mode=review&workspace=w9&returnTo=work";
const UNUSABLE = /This viewer cannot open the next sample/;

// The server's answer for one waiting volume, as the contract documents it.
function item(change = {}) {
  return {
    asset_id: "b2",
    kind: "volume3d",
    name: "case-012.nii.gz",
    revision: 2,
    task: "review",
    status: "pending",
    assigned: true,
    annotation_id: "n7",
    unit: null,
    same_sample: false,
    open: {
      method: "POST",
      path: "/api/assets/b2/viewer?name=ohif&mode=review",
      body: null,
    },
    ...change,
  };
}

// A server that answers the next-sample question and runs the viewer job.
function server({ next = item(), job = {}, steps = 2 } = {}) {
  const calls = [];
  let polls = 0;
  const finished = {
    id: "j1",
    status: "succeeded",
    result: {
      url: "/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review",
    },
    ...job,
  };
  const request = async (path, body) => {
    calls.push(body === undefined ? "GET " + path : "POST " + path);
    if (path.includes("/next-sample?"))
      return next
        ? { viewer: "ohif", mode: "review", remaining: 1, next, message: null }
        : {
            viewer: "ohif",
            mode: "review",
            remaining: 0,
            next: null,
            message: "No more samples are waiting for you in this project.",
          };
    if (path.endsWith("/viewer?name=ohif&mode=review"))
      return { id: "j1", status: "queued", progress_message: "" };
    if (path === "/jobs/j1")
      return ++polls < steps
        ? { id: "j1", status: "running", progress_message: "Converting" }
        : finished;
    throw new Error("Unexpected request " + path);
  };
  return { calls, request };
}

function opening(backend, change = {}) {
  const events = [];
  const options = {
    request: backend.request,
    projectId: "p1",
    mode: "review",
    current: "a1",
    here: HERE,
    save: async () => events.push("saved"),
    leave: (address) => events.push("left " + address),
    started: (id) => events.push("job " + id),
    progress: (text) => events.push(text),
    pause: async (wait) => events.push("pause " + wait),
    ...change,
  };
  return { events, result: openNextSample(options) };
}

test("the next sample is asked of the server, prepared, and opened after the draft is saved", async () => {
  const backend = server();
  const { events, result } = opening(backend);
  assert.deepEqual(await result, {
    opened: true,
    name: "case-012.nii.gz",
    address:
      "https://label.test/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review&workspace=w9&returnTo=work",
  });
  assert.deepEqual(backend.calls, [
    "GET /projects/p1/next-sample?viewer=ohif&mode=review&current=a1",
    "POST /assets/b2/viewer?name=ohif&mode=review",
    "GET /jobs/j1",
    "GET /jobs/j1",
  ]);
  // The draft is saved once the next sample is ready, and only then the tab
  // leaves; the pause afterwards covers a declined leave prompt.
  assert.deepEqual(events, [
    "job j1",
    "Opening case-012.nii.gz…",
    "pause 700",
    "Converting",
    "pause 700",
    "Saving your draft…",
    "saved",
    "Opening case-012.nii.gz…",
    "left https://label.test/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review&workspace=w9&returnTo=work",
    "pause 2000",
  ]);
});

test("with nothing waiting the server's sentence is shown and the sample stays open", async () => {
  const backend = server({ next: null });
  const { events, result } = opening(backend);
  assert.deepEqual(await result, {
    opened: false,
    message: "No more samples are waiting for you in this project.",
  });
  assert.equal(NOTHING_WAITING, (await result).message);
  assert.deepEqual(backend.calls, [
    "GET /projects/p1/next-sample?viewer=ohif&mode=review&current=a1",
  ]);
  // Nothing was saved or left for a sample that stays open.
  assert.deepEqual(events, []);
});

test("a refusal or a failed job keeps the sample open and is shown as it is", async () => {
  const refused = Object.assign(
    new Error("Your project role does not allow this action."),
    { status: 403 },
  );
  const first = opening({
    request: async () => {
      throw refused;
    },
  });
  await assert.rejects(first.result, refused);
  assert.deepEqual(first.events, []);

  const failed = opening(
    server({
      job: { status: "failed", error: "The volume could not be converted." },
    }),
  );
  await assert.rejects(failed.result, /The volume could not be converted\./);
  const cancelled = opening(server({ job: { status: "cancelled" } }));
  await assert.rejects(cancelled.result, /could not be opened: cancelled\./);
  for (const { events } of [failed, cancelled]) {
    assert.ok(!events.includes("saved"));
    assert.ok(!events.some((event) => event.startsWith("left ")));
  }
});

test("only this viewer's launch of the offered sample is started", async () => {
  assert.equal(
    launchPath(item(), "review"),
    "/assets/b2/viewer?name=ohif&mode=review",
  );
  for (const open of [
    null,
    undefined,
    { method: "GET", path: "/api/assets/b2/viewer?name=ohif&mode=review" },
    { method: "POST", path: "/api/assets/c3/viewer?name=ohif&mode=review" },
    { method: "POST", path: "/api/assets/b2/viewer?name=slicer&mode=review" },
    { method: "POST", path: "/api/assets/b2/viewer?name=ohif&mode=annotation" },
    {
      method: "POST",
      path: "/api/assets/b2/viewer-files?name=ohif&mode=review",
    },
    {
      method: "POST",
      path: "https://other.test/api/assets/b2/viewer?name=ohif&mode=review",
    },
    { method: "POST", path: "/api/videos/b2/editor", body: { mode: "review" } },
    { method: "POST", path: 7 },
  ])
    assert.throws(
      () => launchPath(item({ open }), "review"),
      UNUSABLE,
      JSON.stringify(open),
    );
  assert.throws(() => launchPath(item({ asset_id: "" }), "review"), UNUSABLE);
  assert.throws(() => launchPath(null, "review"), UNUSABLE);

  // Nothing is started for an answer this viewer does not accept.
  const backend = server({ next: item({ open: null }) });
  const refused = opening(backend);
  await assert.rejects(refused.result, UNUSABLE);
  assert.equal(backend.calls.length, 1);
  // The open sample is never opened again as its own successor.
  const same = server({
    next: item({
      asset_id: "a1",
      open: {
        method: "POST",
        path: "/api/assets/a1/viewer?name=ohif&mode=review",
        body: null,
      },
    }),
  });
  await assert.rejects(opening(same).result, UNUSABLE);
  assert.equal(same.calls.length, 1);
});

test("the tab only goes to this viewer, on this origin, for that sample and mode", async () => {
  const address = (url) => viewerAddress(url, HERE, item(), "review");
  assert.equal(
    address("/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review"),
    "https://label.test/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review&workspace=w9&returnTo=work",
  );
  // A launch without a workspace page to return to carries nothing over.
  assert.equal(
    viewerAddress(
      "/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review",
      "https://label.test/ohif/monailabel?StudyInstanceUIDs=1.2.3&assetId=a1&mode=review",
      item(),
      "review",
    ),
    "https://label.test/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review",
  );
  for (const url of [
    undefined,
    null,
    "",
    "https://other.test/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review",
    "//other.test/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review",
    "javascript:alert(1)",
    "/?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review",
    "/ohif/viewer?StudyInstanceUIDs=4.5.6&assetId=b2&mode=review",
    "/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=c3&mode=review",
    "/ohif/monailabel?StudyInstanceUIDs=4.5.6&assetId=b2&mode=annotation",
    "/ohif/monailabel?assetId=b2&mode=review",
  ])
    assert.throws(() => address(url), UNUSABLE, String(url));

  // The job's address is checked before the draft is saved or the tab leaves.
  const backend = server({
    job: { result: { url: "https://other.test/ohif/monailabel" } },
  });
  const refused = opening(backend);
  await assert.rejects(refused.result, UNUSABLE);
  assert.ok(!refused.events.includes("saved"));
  assert.ok(!refused.events.some((event) => event.startsWith("left ")));
});
