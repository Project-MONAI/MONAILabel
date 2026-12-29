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

// The names that a model segments. None for a model whose labels its prompt defines, and
// nothing yet where the list of a predefined model has not loaded.
export function availableTargets(state, model) {
  if (
    ["openai-polygons", "openai-chat-polygons", "anthropic-polygons"].includes(
      model.provider,
    )
  )
    return null;
  if (
    ["vista3d", "totalsegmentator-ct", "totalsegmentator-mr"].includes(
      model.provider,
    ) &&
    (model.read_only || model.inherit_targets)
  ) {
    return state.recipes.find((recipe) => recipe.id === model.provider)
      ?.supported_targets;
  }
  return state.project.labels
    .filter((label) => label.id && model.label_ids.includes(label.id))
    .map((label) => label.name);
}

// The same names as a list to look through, in the order of the alphabet: each with its
// color, a label of the project in its own and any other name in its standard one, and
// with its class ID where the model numbers its classes.
export function targetCatalog(state, model) {
  const recipe = state.recipes.find((item) => item.id === model.provider);
  const classIds = recipe?.target_class_ids || {};
  const colors = Object.fromEntries([
    ...Object.entries(recipe?.target_colors || {}).map(([name, color]) => [
      name.toLowerCase(),
      color,
    ]),
    ...state.project.labels.map((label) => [
      label.name.toLowerCase(),
      label.color,
    ]),
  ]);
  return [...(availableTargets(state, model) || [])]
    .sort((a, b) => a.localeCompare(b))
    .map((name) => ({
      name: name[0].toUpperCase() + name.slice(1),
      color: colors[name.toLowerCase()],
      classId: classIds[name.toLowerCase()] ?? null,
    }));
}
