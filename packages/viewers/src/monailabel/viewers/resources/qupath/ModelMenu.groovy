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

import javafx.scene.paint.Color
import javafx.scene.shape.Rectangle

/** What the panel's Model, Version and Target label controls show. */
class ModelMenu {
    static final List<String> MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    /** The versions of a model, oldest first: those of its training setup, or itself alone. */
    static List<Map> versions(List models, Map model) {
        model.learner_id ? models.findAll { it.learner_id == model.learner_id } : [model]
    }

    /** What stands for a model's versions: its training setup, or itself. */
    static String key(Map model) { (String)(model.learner_id ?: model.id) }

    /** The name a model is listed under: that of the newest version of its training setup. */
    static String name(List models, Map model) { versions(models, model).last().name }

    /**
     * The entries of Model: a heading for each group, then each model once. A trained model
     * is the version chosen for its training setup, else its newest.
     */
    static List<Map> entries(List models, Map<String, String> chosen = [:]) {
        List<Map> listed = []
        models.collect { key(it) }.unique().each { String setup ->
            def versions = models.findAll { key(it) == setup }
            listed.add(versions.find { it.id == chosen[setup] } ?: versions.last())
        }
        List<Map> choices = []
        listed.groupBy { it.catalog_group ?: 'Other models' }.each { group, members ->
            choices.add([name: group, heading: true, divider: !choices.empty])
            choices.addAll(members)
        }
        return choices
    }

    /** A version in the Version menu: its number and the day it was trained. */
    static String versionDay(List versions, Map model) {
        String number = 'v' + (versions.indexOf(model) + 1)
        def day = ((model.created_at ?: '') as String) =~ /^(\d{4})-(\d{2})-(\d{2})/
        if (!day.find()) return number
        return number + ' · ' + (day.group(3) as int) + ' ' + MONTHS[(day.group(2) as int) - 1] + ' ' + day.group(1)
    }

    /**
     * The color of a label by its name: the project's, else the standard color that the
     * model's name gets when it becomes a label. Null for a name that is neither.
     */
    static String color(String name, List labels, Map model) {
        String wanted = (name ?: '').trim().toLowerCase()
        def label = (labels ?: []).find { it.id && ((String)it.name).toLowerCase() == wanted }
        if (label?.color) return (String)label.color
        def standard = ((Map)(model?.target_colors ?: [:])).find { key, value -> ((String)key).toLowerCase() == wanted }
        return standard ? (String)standard.value : null
    }

    /** A label's color as a small square: the outline of one for no color, which keeps names in one column. */
    static Rectangle swatch(String color) {
        def square = new Rectangle(12, 12)
        square.arcWidth = 4; square.arcHeight = 4
        square.strokeType = javafx.scene.shape.StrokeType.INSIDE
        fill(square, color)
        return square
    }

    static void fill(Rectangle square, String color) {
        boolean known = color ==~ /#[0-9a-fA-F]{6}/
        square.fill = known ? Color.web(color) : Color.TRANSPARENT
        square.stroke = known ? null : Color.web('#9aa9b9')
    }
}
