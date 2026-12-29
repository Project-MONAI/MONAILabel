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

// Administrators and project managers also see other accounts' running
// desktops, so that they can end them. Those rows cannot be opened.
export const viewerNames = { slicer: "3D Slicer", qupath: "QuPath" };

export const sessionDetails = (session) =>
  [viewerNames[session.viewer], session.mode, session.owner]
    .filter(Boolean)
    .join(" · ");

export const endPrompt = (session, username) =>
  session.owner && session.owner !== username
    ? `End ${session.owner}'s desktop session? Their unsaved viewer edits are discarded.`
    : "End this desktop session? Submit your work first. Unsaved changes in the viewer will be lost.";
