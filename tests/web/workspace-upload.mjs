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
import test, { mock } from "node:test";
import { upload } from "../../packages/server/src/monailabel/server/static/dataset-import.js";

// The browser request as upload() drives it; the test plays the network.
let request;
globalThis.XMLHttpRequest = class {
  constructor() {
    request = this;
    this.headers = {};
    this.upload = {};
    this.aborted = false;
  }
  open(method, url) {
    Object.assign(this, { method, url });
  }
  setRequestHeader(name, value) {
    this.headers[name] = value;
  }
  send(body) {
    this.body = body;
  }
  abort() {
    this.aborted = true;
    this.onabort();
  }
  progress(loaded, total = 100) {
    this.upload.onprogress({ lengthComputable: true, loaded, total });
  }
  reply(status, text) {
    Object.assign(this, { status, responseText: text });
    this.onload();
  }
};
const minutes = (count) => mock.timers.tick(count * 60000);

test("uploads name their account and send large files as a byte stream", async () => {
  const clip = new File(["frames"], "clip.mp4");
  const sent = upload(
    "/projects/p/videos/upload?name=clip.mp4",
    clip,
    () => {},
    "user-1",
  );
  assert.equal(request.method, "POST");
  assert.equal(request.url, "/api/projects/p/videos/upload?name=clip.mp4");
  assert.deepEqual(request.headers, {
    "X-Workspace-User": "user-1",
    "Content-Type": "application/octet-stream",
  });
  assert.equal(request.body, clip);
  request.reply(201, '{"id":"video"}');
  assert.deepEqual(await sent, { id: "video" });

  // A form carries its own content type; no account means no header.
  const form = new FormData();
  const plain = upload("/projects/p/label-imports", form, () => {});
  assert.deepEqual(request.headers, {});
  request.reply(409, '{"detail":"Account changed. Reload before submitting."}');
  await assert.rejects(plain, /Account changed/);
});

test("a slow upload that keeps moving is not cut off, and the server gets time to process it", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const seen = [];
    const sent = upload("/x", new FormData(), (value) => seen.push(value));
    // Twenty minutes of steady progress: four times the old fixed limit.
    for (let step = 1; step <= 20; step++) {
      minutes(1);
      request.progress(step * 5);
    }
    assert.equal(request.aborted, false);
    assert.equal(seen.at(-1), 1);
    // All bytes sent. Reading a long video on the server takes a while.
    request.upload.onload();
    minutes(25);
    assert.equal(request.aborted, false);
    request.reply(201, '{"id":"video"}');
    assert.deepEqual(await sent, { id: "video" });
    // A finished request leaves no timer behind.
    minutes(60);
    assert.equal(request.aborted, false);
  } finally {
    mock.timers.reset();
  }
});

test("a stalled upload and an unresponsive server end with their own messages", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const stalled = upload("/x", new FormData(), () => {});
    minutes(1);
    request.progress(10);
    minutes(1.9);
    assert.equal(request.aborted, false);
    minutes(0.2);
    assert.equal(request.aborted, true);
    await assert.rejects(stalled, /upload stalled/);

    const silent = upload("/x", new FormData(), () => {});
    request.progress(100);
    request.upload.onload();
    minutes(29);
    assert.equal(request.aborted, false);
    minutes(2);
    assert.equal(request.aborted, true);
    await assert.rejects(silent, /still processing this file/);
  } finally {
    mock.timers.reset();
  }
});

test("upload failures report the server's reason or the status", async () => {
  const refused = upload("/x", new FormData(), () => {});
  request.reply(413, '{"detail":"Video exceeds 2 GiB."}');
  await assert.rejects(refused, /Video exceeds 2 GiB\./);
  const proxy = upload("/x", new FormData(), () => {});
  request.reply(502, "<html>Bad Gateway</html>");
  await assert.rejects(proxy, /Server returned HTTP 502\./);
  const offline = upload("/x", new FormData(), () => {});
  request.onerror();
  await assert.rejects(offline, /Connection lost/);
});
