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

// Run with an installed, current extension: QuPath script tests/qupath/label_colors.groovy
import qupath.lib.common.ColorTools
import qupath.lib.objects.classes.PathClass
import org.monailabel.qupath.MaskObjects

try {
    def rgb = { int r, int g, int b -> ColorTools.packRGB(r, g, b) }

    // QuPath derives a color from a class's name; a project label shows the project's instead.
    int derived = PathClass.fromString('Gland').color
    assert derived != rgb(255, 0, 255)
    def gland = MaskObjects.pathClass([id: 1, name: 'Gland', color: '#ff00ff'])
    assert gland.is(PathClass.fromString('Gland')) && gland.color == rgb(255, 0, 255)

    // A color changed in the project recolors the class already in use, whatever the case of its digits.
    assert MaskObjects.pathClass([id: 1, name: 'Gland', color: '#FF8000']).is(gland)
    assert gland.color == rgb(255, 128, 0)

    // Without a color in the payload, or with one that is not #rrggbb, the class keeps the color it has.
    int stroma = PathClass.fromString('Stroma').color
    assert MaskObjects.pathClass([id: 2, name: 'Stroma']).color == stroma
    for (def color : [null, '', 'orange', '#ff80', '#ff8000ff', 'ff8000', 16744448])
        assert MaskObjects.pathClass([id: 2, name: 'Stroma', color: color]).color == stroma
    assert MaskObjects.pathClass([id: 1, name: 'Gland']).color == rgb(255, 128, 0)

    // The class list has the foreground labels in their colors; classes that are not project labels are left alone.
    def unrelated = PathClass.fromString('Tumor')
    def cellType = PathClass.fromString('Gland: Tumor') // As classification names a cell type of a label.
    def background = PathClass.fromString('Background')
    int tumor = unrelated.color, typed = cellType.color, behind = background.color
    def labels = [[id: 0, name: 'Background', color: '#000000'], [id: 1.0d, name: 'Gland', color: '#00c8ff'],
                  [id: 2, name: 'Stroma'], [id: 3L, name: 'Lumen', color: '#102030']]
    def classes = MaskObjects.classes(labels)
    assert classes*.toString() == ['Gland', 'Stroma', 'Lumen']
    assert classes*.color == [rgb(0, 200, 255), stroma, rgb(16, 32, 48)]
    assert unrelated.color == tumor && cellType.color == typed && background.color == behind

    // Objects traced from a mask are drawn in the project's color, and so are those classified before.
    byte[] mask = new byte[8 * 6]
    mask[1 * 8 + 1] = 1; mask[4 * 8 + 5] = 3; mask[2 * 8 + 6] = 2
    def objects = MaskObjects.decode(mask, 8, 6, labels.collect { it.name == 'Gland' ? it + [color: '#ff00ff'] : it })
    def named = { String name -> objects.find { it.name == name } }
    assert objects*.name.sort() == ['Gland', 'Lumen', 'Stroma']
    assert named('Gland').pathClass.is(gland) && named('Gland').pathClass.color == rgb(255, 0, 255)
    assert named('Lumen').pathClass.color == rgb(16, 32, 48) && named('Stroma').pathClass.color == stroma

    // Recoloring a label is not an edit of the draft.
    def signature = MaskObjects.signature(objects)
    MaskObjects.pathClass([id: 1, name: 'Gland', color: '#123456'])
    assert named('Gland').pathClass.color == rgb(0x12, 0x34, 0x56) && MaskObjects.signature(objects) == signature
    println 'QUPATH_LABEL_COLORS_OK'
    System.exit(0)
} catch (Throwable error) {
    // A failed assertion would otherwise leave QuPath waiting instead of ending the run.
    error.printStackTrace(); System.exit(1)
}
