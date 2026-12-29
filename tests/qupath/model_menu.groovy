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

// Run with an installed, current extension: QuPath script tests/qupath/model_menu.groovy
import javafx.scene.paint.Color
import org.monailabel.qupath.ModelMenu

try {
    def vista = [id: 'vista', name: 'VISTA3D', catalog_group: 'Radiology segmentation',
                 supported_targets: ['Left kidney', 'Lesion', 'Liver'],
                 target_colors: ['Left kidney': '#b95d39', Liver: '#dd8265']]
    def trained = (1..3).collect { day ->
        [id: 'unet-' + day, name: day == 3 ? 'Spleen U-Net' : 'Spleen U-Net draft', learner_id: 'setup',
         catalog_group: 'Trained models', created_at: "2026-12-0${day}T09:00:00Z".toString()]
    }
    def other = [id: 'other', name: 'Liver U-Net', learner_id: 'other-setup', catalog_group: 'Trained models']
    def models = [vista] + trained + [other]
    def listed = { Map chosen -> ModelMenu.entries(models, chosen).collect { it.heading ? '# ' + it.name : it.id } }

    // A trained model is listed once: as its newest version until another is chosen.
    assert listed([:]) == ['# Radiology segmentation', 'vista', '# Trained models', 'unet-3', 'other']
    assert listed([setup: 'unet-1']) == ['# Radiology segmentation', 'vista', '# Trained models', 'unet-1', 'other']
    assert listed([setup: 'deleted']) == listed([:])
    def entries = ModelMenu.entries(models, [:])
    assert entries.findAll { it.heading }*.divider == [false, true]
    // Whichever version stands for it, the model keeps the name of its newest version.
    assert trained.collect { ModelMenu.name(models, it) }.unique() == ['Spleen U-Net']
    assert ModelMenu.name(models, vista) == 'VISTA3D' && ModelMenu.key(vista) == 'vista'
    assert ModelMenu.key(trained[0]) == 'setup'

    // Version lists the versions of the model, with the day each was trained.
    def versions = ModelMenu.versions(models, trained[1])
    assert versions*.id == ['unet-1', 'unet-2', 'unet-3']
    assert versions.reverse().collect { ModelMenu.versionDay(versions, it) } ==
        ['v3 · 3 Dec 2026', 'v2 · 2 Dec 2026', 'v1 · 1 Dec 2026']
    assert ModelMenu.versions(models, vista) == [vista] && ModelMenu.versions(models, other) == [other]
    assert ModelMenu.versionDay([other], other) == 'v1'

    // A label is drawn in the project's color, else in the standard color of the model's name.
    def labels = [[id: 0, name: 'Background', color: '#000000'], [id: 1, name: 'Liver', color: '#1f6fd0']]
    assert ModelMenu.color(' liver ', labels, vista) == '#1f6fd0'
    assert ModelMenu.color('left kidney', labels, vista) == '#b95d39'
    assert ModelMenu.color('Lesion', labels, vista) == null
    assert ModelMenu.color('Background', labels, vista) == null
    assert ModelMenu.color('', labels, vista) == null && ModelMenu.color(null, null, null) == null
    assert ModelMenu.color('Left kidney', labels, other) == null

    // The square beside a name: its color, or the outline of a square that keeps the names in one column.
    def square = ModelMenu.swatch('#1f6fd0')
    assert square.width == 12 && square.height == 12 && square.fill == Color.web('#1f6fd0') && square.stroke == null
    assert ModelMenu.swatch(null).fill == Color.TRANSPARENT && ModelMenu.swatch('blue').fill == Color.TRANSPARENT
    assert ModelMenu.swatch(null).stroke == Color.web('#9aa9b9') && ModelMenu.swatch(null).layoutBounds.width == 12
    ModelMenu.fill(square, null)
    assert square.fill == Color.TRANSPARENT && square.stroke == Color.web('#9aa9b9')

    println 'QUPATH_MODEL_MENU_OK'
    System.exit(0)
} catch (Throwable error) {
    // A failed assertion would otherwise leave QuPath waiting instead of ending the run.
    error.printStackTrace(); System.exit(1)
}
