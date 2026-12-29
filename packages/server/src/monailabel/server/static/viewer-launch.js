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

// Reserve a tab during the click, before viewer preparation outlasts browser activation.
export function desktopTarget(url = new URL(location.href)) {
  if (url.searchParams.get("desktop") === "browser") return "browser";
  const host = url.hostname.toLowerCase();
  return host === "localhost" || host === "[::1]" || /^127\./.test(host)
    ? "auto"
    : "browser";
}

// The server needs review access for review mode and annotation access to save
// an annotation draft, so the role decides the mode, not the page.
export function viewerMode(roles = [], requested, annotated = false) {
  const review = roles.some((r) => r === "manager" || r === "reviewer");
  if (requested === "review" && review) return "review";
  if (roles.some((r) => r === "manager" || r === "annotator"))
    return "annotation";
  return review && annotated ? "review" : null;
}

export function reserveViewerTab() {
  const tab = window.open("/static/viewer-launch.html", "_blank");
  if (tab) tab.opener = null;
  return tab;
}

export function openPreparedViewer(url, tab, automatic = false) {
  if (tab) {
    // Closing or navigating away cancels automatic navigation, not the server job.
    if (!isLoadingTab(tab)) return false;
    tab.location.replace(url);
    return true;
  }
  if (automatic) {
    // Chat responses arrive after browser activation expires. Same-tab navigation
    // also lets a blocked popup complete without requiring another click.
    window.location.assign(url);
    return true;
  }
  return false;
}

export function closePendingViewer(tab) {
  if (isLoadingTab(tab)) tab.close();
}

function isLoadingTab(tab) {
  if (!tab || tab.closed) return false;
  try {
    return (
      tab.location.href === "about:blank" ||
      tab.location.href ===
        new URL("/static/viewer-launch.html", location.origin).href
    );
  } catch {
    // A tab the user has navigated elsewhere is no longer our loading page.
    return false;
  }
}
