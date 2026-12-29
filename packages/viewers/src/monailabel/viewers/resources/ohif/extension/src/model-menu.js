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


// What the panel's Model, Version and Target label controls show.

/**
 * One entry for each model. The versions of a trained model share an entry, which
 * stands for the selected version, else the one chosen last, else the newest.
 */
export function modelEntries(models, selected, remembered = {}) {
  const families = new Map();
  for (const model of models) {
    const key = model.learner_id || model.id;
    if (!families.has(key)) families.set(key, []);
    families.get(key).push(model);
  }
  return [...families].map(([key, versions]) => ({
    key,
    versions,
    name: versions.at(-1).name,
    group: versions[0].catalog_group || "Trained models",
    chosen:
      versions.find((model) => model.id === selected) ||
      versions.find((model) => model.id === remembered[key]) ||
      versions.at(-1),
  }));
}

const MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

/** A version in the Version menu: its number and the day it was trained. */
export function versionDay(versions, model) {
  const number = `v${versions.indexOf(model) + 1}`;
  const day = /^(\d{4})-(\d{2})-(\d{2})/.exec(model.created_at || "");
  return day
    ? `${number} · ${Number(day[3])} ${MONTHS[day[2] - 1]} ${day[1]}`
    : number;
}

/**
 * The color of the label named in Target label: the project's, else the standard
 * color that the model's name gets when it becomes a label. None for another name.
 */
export function targetColor(name, labels, model) {
  const wanted = String(name || "")
    .trim()
    .toLocaleLowerCase();
  const named = (value) => value.toLocaleLowerCase() === wanted;
  return (
    (labels || []).find((label) => label.id && named(label.name))?.color ||
    Object.entries(model?.target_colors || {}).find(([key]) => named(key))?.[1] ||
    ""
  );
}
