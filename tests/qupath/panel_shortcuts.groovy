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

// Run with an installed, current extension: QuPath script tests/qupath/panel_shortcuts.groovy
import javafx.scene.input.KeyCode
import javafx.scene.input.KeyEvent
import javafx.scene.control.OverrunStyle
import javafx.scene.text.Font
import javafx.scene.text.Text
import javafx.scene.text.TextBoundsType
import java.util.concurrent.atomic.AtomicBoolean
import org.monailabel.qupath.PanelLayout
import org.monailabel.qupath.PanelShortcuts

try {
    def press = { KeyCode code, boolean shift, boolean control, boolean alt, boolean meta = false ->
        new KeyEvent(KeyEvent.KEY_PRESSED, '', '', code, shift, control, alt, meta) }

    // The letters of the other viewers, each with Alt+Shift, and named that way in a tooltip.
    def letters = [update: KeyCode.U, submit: KeyCode.S, good: KeyCode.G, changes: KeyCode.R,
        'previous-label': KeyCode.OPEN_BRACKET, 'next-label': KeyCode.CLOSE_BRACKET, mask: KeyCode.M, prompt: KeyCode.P,
        next: KeyCode.N, 'and-next': KeyCode.ENTER]
    assert PanelShortcuts.KEYS == letters
    letters.each { name, code -> assert PanelShortcuts.action(press(code, true, false, true), false) == name }
    assert PanelShortcuts.keys('submit').displayText == 'Alt+Shift+S'
    assert PanelShortcuts.tip('Submit', 'submit') == 'Submit (Alt+Shift+S)'
    assert PanelShortcuts.tip('Step', 'previous-label', 'next-label') == 'Step (Alt+Shift+[, Alt+Shift+])'
    // Enter is named by its word, and it is the one key taken before QuPath's viewer can answer it.
    assert PanelShortcuts.tip('Submit and next', 'and-next') == 'Submit and next (Alt+Shift+Enter)'
    assert PanelShortcuts.tip('Next sample', 'next') == 'Next sample (Alt+Shift+N)'
    assert PanelShortcuts.EARLY == ['and-next'] as Set

    // While a text field has the keyboard no key is a shortcut.
    letters.each { name, code -> assert PanelShortcuts.action(press(code, true, false, true), true) == null }
    assert !PanelShortcuts.typing(null) && !PanelShortcuts.typing('a viewer')

    // QuPath's own keys are never taken: a letter alone, with Shift, with Ctrl, or with any other modifier.
    letters.values().each { code ->
        [[false, false, false, false], [true, false, false, false], [false, true, false, false], [true, true, false, false],
         [false, false, true, false], [true, true, true, false], [false, true, true, false], [true, false, true, true],
         [false, false, false, true]].each { shift, control, alt, meta ->
            assert PanelShortcuts.action(press(code, shift, control, alt, meta), false) == null
        }
    }
    [KeyCode.A, KeyCode.D, KeyCode.ESCAPE, KeyCode.SPACE].each {
        assert PanelShortcuts.action(press(it, true, false, true), false) == null
    }
    // Releasing or typing a key is not a press.
    assert PanelShortcuts.action(new KeyEvent(KeyEvent.KEY_RELEASED, '', '', KeyCode.S, true, false, true, false), false) == null

    // The target label steps around the ends, whatever the case of what was typed.
    def names = ['Nuclei', 'Stroma', 'Lumen']
    assert PanelShortcuts.step(names, 'Nuclei', 1) == 'Stroma' && PanelShortcuts.step(names, ' stroma ', 1) == 'Lumen'
    assert PanelShortcuts.step(names, 'Lumen', 1) == 'Nuclei' && PanelShortcuts.step(names, 'Nuclei', -1) == 'Lumen'
    assert PanelShortcuts.step(names, '', 1) == 'Nuclei' && PanelShortcuts.step(names, null, -1) == 'Lumen'
    assert PanelShortcuts.step(names, 'Gland', 1) == 'Nuclei' && PanelShortcuts.step(names, 'Gland', -1) == 'Lumen'
    assert PanelShortcuts.step(['Nuclei'], 'Nuclei', 1) == 'Nuclei' && PanelShortcuts.step([], 'Nuclei', 1) == null

    // The status keeps the height of its lines, and a button the width of its widest text.
    def font = Font.font(13)
    double line = PanelLayout.height(font, 1)
    assert PanelLayout.STATUS_LINES == 3 && line > 10
    assert PanelLayout.height(font, 3) > 2.5 * line && PanelLayout.height(font, 3) <= 3 * line
    // A label cuts a long text with this JavaFX helper: at the status height it keeps three lines
    // in the fonts and sizes a desktop may give the panel, neither two nor four.
    def clip = Class.forName('com.sun.javafx.scene.control.skin.Utils').methods.find {
        it.name == 'computeClippedWrappedText' && it.parameterCount == 9 }
    assert clip != null
    String message = 'A long answer wraps over several lines of the panel. ' * 8
    def central = TextBoundsType.LOGICAL_VERTICAL_CENTER
    for (family in ['System', 'DejaVu Sans', 'Liberation Sans', 'Serif']) for (size in [10d, 11d, 12d, 13d, 14d, 15d, 18d]) {
        def chosen = Font.font(family, size)
        def one = new Text('Ag'); one.font = chosen; one.boundsType = central
        for (kept in [1, 2, 3, 4]) {
            String shown = clip.invoke(null, chosen, message, 368d, PanelLayout.height(chosen, kept), 0d,
                OverrunStyle.ELLIPSIS, '...', new AtomicBoolean(), central)
            def wrapped = new Text(shown); wrapped.font = chosen; wrapped.wrappingWidth = 368; wrapped.boundsType = central
            assert shown.endsWith('...') && shown.length() < message.length()
            assert Math.round(wrapped.layoutBounds.height / one.layoutBounds.height) == kept : "${chosen.name} ${size}: ${kept} lines"
        }
    }
    def texts = ['Save QuPath draft', 'QuPath draft saved']
    assert PanelLayout.width(font, texts) == texts.collect { PanelLayout.width(font, [it]) }.max()
    assert PanelLayout.width(font, texts) > PanelLayout.width(font, ['Save'])
    println 'QUPATH_PANEL_SHORTCUTS_OK'
    System.exit(0)
} catch (Throwable error) {
    // A failed assertion would otherwise leave QuPath waiting instead of ending the run.
    error.printStackTrace(); System.exit(1)
}
