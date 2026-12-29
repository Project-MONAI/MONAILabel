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
package org.monailabel.qupath

import java.util.function.Consumer
import javafx.event.ActionEvent
import org.controlsfx.control.action.Action
import qupath.lib.gui.QuPathGUI
import qupath.lib.gui.actions.ActionTools
import qupath.lib.gui.localization.QuPathResources

/** Send QuPath's own Save and Save As through the assistant's guarded draft save. */
class NativeSave {
    /** The actions behind File > Save and File > Save As. Their menu items and shortcuts both run them. */
    static List<Action> actions(QuPathGUI qupath) {
        ['Action.File.save', 'Action.File.saveAs'].collect { name ->
            def item = qupath.lookupMenuItem(QuPathResources.getString('Menu.File'), QuPathResources.getString(name))
            item == null ? null : ActionTools.getActionProperty(item)
        }.findAll { it != null }
    }

    /** QuPath's own save runs only when the assistant declines, as it does for another image. */
    static void route(Action action, Closure<Boolean> assistant) {
        Consumer<ActionEvent> original = action.eventHandler
        action.eventHandler = { ActionEvent event -> if (!assistant()) original.accept(event) } as Consumer<ActionEvent>
    }

    /** Whether both of QuPath's saves now pass through the assistant. */
    static boolean install(QuPathGUI qupath, Closure<Boolean> assistant) {
        try {
            def found = actions(qupath)
            if (found.size() != 2) return false
            found.each { route(it, assistant) }
            return true
        } catch (Exception ignored) {
            // A QuPath whose menu differs keeps its own Save, which the guard notices afterwards.
            return false
        }
    }
}
