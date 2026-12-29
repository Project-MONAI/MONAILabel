# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A vision model's advice on generated masks: what is sent, what is believed, what stays."""

import base64
import io
import json
import re
import time
from pathlib import Path
from threading import Event

import httpx
import numpy as np
import pytest
from PIL import Image

from monailabel.core.errors import DomainError
from monailabel.core.evaluation import EvaluationReservation
from monailabel.core.label_work import ISSUE_LIMIT, NOTE_LIMIT, Outline, SliceAdvice, Unanswered
from monailabel.core.models import (
    Annotation,
    Asset,
    Job,
    Label,
    ModelRecord,
    Proposal,
    RegionProposal,
    ReviewDecision,
    SliceScope,
    SlideInfo,
    SlideLevel,
)
from monailabel.core.ports import MaskSlice
from monailabel.core.video import TrackKeyframe, VideoTrackingProposal, VideoTrackingRequest
from monailabel.providers import mask_review
from monailabel.providers.mask_review import (
    CUT_OFF,
    GAP,
    INSTRUCTIONS,
    INVALID,
    LAYOUTS,
    OUTLINE,
    REFUSED,
    TINT,
    RemoteMaskReviewer,
    window,
)
from monailabel.providers.vision import VISION_PROVIDERS
from monailabel.server import mask_checks, mask_corrections
from monailabel.server.slice_views import Case, areas, choose, ends, layout

# The real client, kept so that a test can stand in for the model more than once.
CLIENT = httpx.Client
LIVER = Label(id=1, name="Liver")
# The most a model can say for a picture, and an answer against one, as the model words them.
GOOD = {
    "verdict": "correct",
    "problems": [],
    "label_visible": True,
    "explanation": "The outline follows the label.",
    "corrected_outline": [],
}
FLAGGED = {**GOOD, "verdict": "needs_correction", "problems": ["leak"], "explanation": ""}


def reply(provider, text):
    """A complete answer in each provider's own envelope."""
    if provider == "openai-chat-polygons":
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}
    if provider == "anthropic-polygons":
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": text}]}
    return {
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
    }


def sent(provider, body):
    """Instructions, question, schema and decoded images of one request."""
    if provider == "anthropic-polygons":
        content = body["messages"][0]["content"]
        encoded = [part["source"]["data"] for part in content[1:]]
        return body["system"], content[0]["text"], body["output_config"]["format"], encoded
    if provider == "openai-chat-polygons":
        content = body["messages"][-1]["content"]
        encoded = [part["image_url"]["url"].split(",")[1] for part in content[1:]]
        schema = body["response_format"]["json_schema"]
        return body["messages"][0]["content"], content[0]["text"], schema, encoded
    content = body["input"][0]["content"]
    encoded = [part["image_url"].split(",")[1] for part in content[1:]]
    return body["instructions"], content[0]["text"], body["text"]["format"], encoded


def panels(image):
    """The plain panel, the annotated panel and the gap between them, as one image holds them."""
    content = base64.b64decode(image) if isinstance(image, str) else image
    pair = np.asarray(Image.open(io.BytesIO(content)).convert("RGB"))
    width = (pair.shape[1] - GAP) // 2
    return pair[:, :width], pair[:, width + GAP :], pair[:, width : width + GAP]


def answer_with(monkeypatch, respond):
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: CLIENT(transport=httpx.MockTransport(respond), **kw)
    )


def vision_model(provider="openai-chat-polygons", **config):
    return ModelRecord(
        project_id="project",
        name="Checker",
        provider=provider,
        label_ids=[0],
        config={"url": "https://vision.test/v1", "model": "checker-1", **config},
    )


def slice_view(volume=True):
    """A 60×80 slice whose label is a 20×30 rectangle away from every border."""
    rows, columns = np.mgrid[0:60, 0:80]
    image = (40 + rows + columns).astype(np.float32)[..., None]
    mask = np.zeros((60, 80), bool)
    mask[20:40, 30:60] = True
    return MaskSlice(
        image if volume else np.repeat(image / 200, 3, axis=-1),
        mask,
        (20, 30, 39, 59),
        volume,
        "axial" if volume else "",
    )


def review(provider, monkeypatch, payload, view=None, **kwargs):
    def respond(_):
        if isinstance(payload, httpx.Response):
            return payload
        return httpx.Response(200, json=payload)

    answer_with(monkeypatch, respond)
    return RemoteMaskReviewer(lambda *_: "test-only-token").review(
        view or slice_view(), LIVER, "", vision_model(provider, **kwargs)
    )


@pytest.mark.parametrize("provider", VISION_PROVIDERS)
def test_one_image_shows_the_plain_and_the_annotated_window_and_the_advice_is_read(
    monkeypatch, provider
):
    bodies, lookups = [], []

    def respond(request):
        if provider == "anthropic-polygons":
            assert request.headers["x-api-key"] == "test-only-token"
        else:
            assert request.headers["Authorization"] == "Bearer test-only-token"
        bodies.append(json.loads(request.content))
        text = json.dumps(
            {
                "verdict": "needs_correction",
                "problems": ["leak", "shifted"],
                "label_visible": True,
                "explanation": "Spills\ninto the\tstomach.\x00 <b>See</b> the upper edge.",
                # Corners in pixels of one 320×240 panel, as whole and as fractional numbers.
                "corrected_outline": [
                    {"points": [{"x": 0, "y": 0}, {"x": 320, "y": 0}, {"x": 160.0, "y": 240}]}
                ],
            }
        )
        return httpx.Response(200, json=reply(provider, text))

    answer_with(monkeypatch, respond)

    def credential(project_id, identifier):
        lookups.append((project_id, identifier))
        return "test-only-token"

    view = slice_view()
    result = RemoteMaskReviewer(credential).review(
        view, LIVER, "Include the caudate lobe.", vision_model(provider, credential_id="saved")
    )
    assert result == SliceAdvice(
        verdict="needs_correction",
        issues=["leak", "shifted"],
        # One line of printable text. Markup stays text for the page to escape.
        note="Spills into the stomach. <b>See</b> the upper edge.",
        visible=True,
        # The outline is kept in pixels of the 60×80 picture, which the panel shows fourfold.
        corrected_outline=[Outline(points=[(0, 0), (80, 0), (40, 60)])],
    )
    assert lookups == [("project", "saved")] and len(bodies) == 1
    instructions, question, schema, encoded = sent(provider, bodies[0])
    assert bodies[0]["model"] == "checker-1"
    assert instructions == INSTRUCTIONS
    assert json.loads(question) == {
        "label": "Liver",
        "guide": "Include the caudate lobe.",
        "picture": LAYOUTS["axial"],
        "width": 320,
        "height": 240,
        "annotation_present": True,
    }
    described = schema["schema"]
    assert set(described["required"]) == set(described["properties"]) == set(GOOD)
    assert described["additionalProperties"] is False
    # The model says whether the picture is correct. It is not asked how sure it is.
    assert described["properties"]["verdict"]["enum"] == ["correct", "needs_correction"]
    assert "confidence" not in json.dumps(described) and "confidence" not in INSTRUCTIONS
    assert described["properties"]["problems"]["items"]["enum"] == [
        "leak",
        "missing_part",
        "shifted",
        "not_annotated",
        "absent_here",
        "other",
    ]
    corner = described["$defs"]["Point"]["properties"]
    # Not every provider's schema can hold a corner inside one panel, so the words do.
    assert "width and height are those of one panel, not of the whole image" in INSTRUCTIONS
    assert "a point has the same coordinates in either panel" in INSTRUCTIONS
    if provider == "anthropic-polygons":
        assert "maximum: 320" in corner["x"]["description"]
        assert "maximum: 240" in corner["y"]["description"]
    else:
        assert schema["strict"] is True and schema["name"] == "mask_advice"
        assert described["properties"]["explanation"]["maxLength"] == NOTE_LIMIT
        assert described["properties"]["problems"]["maxItems"] == ISSUE_LIMIT
        assert (corner["x"]["maximum"], corner["y"]["maximum"]) == (320, 240)
    # Exactly one image: the plain window, a black gap, and the same window annotated.
    assert len(encoded) == 1
    assert Image.open(io.BytesIO(base64.b64decode(encoded[0]))).size == (320 + 8 + 320, 240)
    plain, annotated, gap = panels(encoded[0])
    assert plain.shape == annotated.shape == (240, 320, 3)
    assert gap.shape == (240, GAP, 3) and not gap.any()
    yellow = (annotated == OUTLINE).all(axis=-1)
    assert yellow.any() and not (plain == OUTLINE).all(axis=-1).any()
    # The outline lies on the label's own edge pixels and nowhere else.
    rows, columns = window(view)
    scale = plain.shape[0] // (rows.stop - rows.start)
    label = np.kron(view.mask[rows, columns], np.ones((scale, scale), bool))
    assert not (yellow & ~label).any()
    inner = np.zeros_like(label)
    inner[1:-1, 1:-1] = (
        label[1:-1, 1:-1] & label[:-2, 1:-1] & label[2:, 1:-1] & label[1:-1, :-2] & label[1:-1, 2:]
    )
    assert yellow[label & ~inner].all()
    # A line along the edge, not a filled shape: what the label covers stays visible
    # under a light tint, and nothing outside the label differs from the plain panel.
    assert not yellow[label.shape[0] // 2, label.shape[1] // 2]
    assert yellow.sum() * 4 < label.sum()
    assert (plain[~label] == annotated[~label]).all()
    inside = label & ~yellow
    tinted = (1 - TINT) * plain[inside] + TINT * np.array(OUTLINE)
    assert np.abs(annotated[inside] - tinted).max() <= 1
    assert (annotated[inside] != plain[inside]).any(axis=-1).all()


REFUSALS = {
    "openai-chat-polygons": [
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": None, "refusal": "No. <script>private</script>"},
                }
            ]
        },
        {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]},
    ],
    "openai-polygons": [
        {
            "status": "completed",
            "output": [
                {"type": "message", "content": [{"type": "refusal", "refusal": "No. private"}]}
            ],
        }
    ],
    "anthropic-polygons": [
        {"stop_reason": "refusal", "content": [{"type": "text", "text": json.dumps(GOOD)}]}
    ],
}
CUT = {
    "openai-chat-polygons": {
        "choices": [{"finish_reason": "length", "message": {"content": json.dumps(GOOD)}}]
    },
    "openai-polygons": {"status": "incomplete", "output": []},
    "anthropic-polygons": {
        "stop_reason": "max_tokens",
        "content": [{"type": "text", "text": json.dumps(GOOD)}],
    },
}
TRIANGLE = [{"x": 1, "y": 1}, {"x": 9, "y": 1}, {"x": 5, "y": 9}]
MALFORMED = [
    "It looks right to me.",
    "[]",
    "null",
    json.dumps({**GOOD, "problems": ["leak"]}),  # A correct picture has no problems.
    # An annotation is on the picture: it is not correct when the label is not visible.
    json.dumps({**GOOD, "label_visible": False}),
    json.dumps({**GOOD, "verdict": "approved"}),
    json.dumps({**GOOD, "verdict": "looks_right"}),
    json.dumps({**GOOD, "verdict": "accept", "accept": True}),
    json.dumps({**GOOD, "decision": "accepted"}),
    json.dumps({**GOOD, "confidence": 0.99}),
    json.dumps({**FLAGGED, "problems": ["leaks"]}),
    json.dumps({**FLAGGED, "problems": ["leak"] * (ISSUE_LIMIT + 1)}),
    json.dumps({key: value for key, value in GOOD.items() if key != "explanation"}),
    json.dumps({**GOOD, "explanation": ["a", "list"]}),
    json.dumps({**GOOD, "problems": "leak"}),
    json.dumps({**GOOD, "verdict": ["correct"]}),
    json.dumps({**GOOD, "label_visible": "yes"}),
    json.dumps({**FLAGGED, "corrected_outline": "a box"}),
    json.dumps({**FLAGGED, "corrected_outline": [{"points": TRIANGLE[:2]}]}),
    json.dumps({**FLAGGED, "corrected_outline": [{"points": [*TRIANGLE, {"x": -1, "y": 1}]}]}),
    json.dumps({**FLAGGED, "corrected_outline": [{"points": [*TRIANGLE, {"x": "1", "y": 1}]}]}),
    json.dumps({**FLAGGED, "corrected_outline": [{"points": TRIANGLE}] * 9}),
    "[" * 5000 + "]" * 5000,
]


@pytest.mark.parametrize("provider", VISION_PROVIDERS)
def test_a_refused_cut_off_or_malformed_answer_is_never_a_judgement(monkeypatch, provider):
    cases = (
        [(payload, REFUSED) for payload in REFUSALS[provider]]
        + [(CUT[provider], CUT_OFF)]
        + [(reply(provider, text), INVALID) for text in MALFORMED]
        + [
            (httpx.Response(200, text="<html>Service page</html>"), INVALID),
            ([], INVALID),
            ({}, INVALID),
            ({"choices": {}, "output": {}, "content": {}}, INVALID),
        ]
    )
    for payload, reason in cases:
        result = review(provider, monkeypatch, payload)
        assert result == SliceAdvice(verdict="cannot_tell", reason=reason), payload
        # Only this application's own sentence is kept, never the provider's text.
        assert "private" not in result.model_dump_json()
    # The same envelopes do carry a valid answer, so the cases above test the answers.
    assert review(provider, monkeypatch, reply(provider, json.dumps(GOOD))).verdict == "looks_right"


def test_a_note_is_capped_and_repeated_issues_count_once(monkeypatch):
    long = {**GOOD, "explanation": "x" * 5000}
    result = review(
        "openai-chat-polygons", monkeypatch, reply("openai-chat-polygons", json.dumps(long))
    )
    assert result == SliceAdvice(verdict="looks_right", note="x" * NOTE_LIMIT, visible=True)
    twice = {**FLAGGED, "problems": ["leak", "leak"]}
    result = review("openai-polygons", monkeypatch, reply("openai-polygons", json.dumps(twice)))
    assert result == SliceAdvice(verdict="needs_correction", issues=["leak"], visible=True)
    triangle = Outline(points=[(1, 1), (9, 1), (5, 9)])
    for contradiction in (
        {"verdict": "looks_right", "issues": ["leak"]},
        {"verdict": "looks_right", "reason": "No reason belongs to a judgement."},
        {"verdict": "cannot_tell", "note": "x" * (NOTE_LIMIT + 1)},
        {"verdict": "cannot_tell", "visible": True},
        {"verdict": "looks_right", "visible": True, "corrected_outline": [triangle]},
        {"verdict": "needs_correction", "visible": False, "corrected_outline": [triangle]},
        {"verdict": "needs_correction", "corrected_outline": [triangle]},
    ):
        with pytest.raises(ValueError):
            SliceAdvice(**contradiction)


def test_a_corrected_outline_is_kept_in_the_pixels_of_the_picture_or_not_at_all(monkeypatch):
    # A 30-pixel label far from the borders of a large picture: a 110-pixel window from
    # row 855 and column 1360, shown fourfold in a 440-pixel panel.
    view = MaskSlice(
        np.zeros((2000, 3000, 1), np.float32),
        np.zeros((2000, 3000), bool),
        (900, 1400, 919, 1429),
        True,
        "axial",
    )
    view.mask[900:920, 1400:1430] = True

    def drawn(**answer):
        text = json.dumps({**FLAGGED, **answer})
        return review(
            "openai-chat-polygons", monkeypatch, reply("openai-chat-polygons", text), view
        )

    corners = [{"x": 0, "y": 0}, {"x": 440, "y": 440}, {"x": 220, "y": 110}]
    result = drawn(corrected_outline=[{"points": corners}, {"points": corners[::-1]}])
    assert result.verdict == "needs_correction" and result.visible is True
    assert [outline.points for outline in result.corrected_outline] == [
        [(1360, 855), (1470, 965), (1415, 882.5)],
        [(1415, 882.5), (1470, 965), (1360, 855)],
    ]
    # A corner outside the panel is not a drawing of this picture. The verdict stands.
    for beyond in ({"x": 440.5, "y": 10}, {"x": 10, "y": 441}, {"x": 1e9, "y": 0}):
        result = drawn(corrected_outline=[{"points": [*corners, beyond]}])
        assert result == SliceAdvice(verdict="needs_correction", issues=["leak"], visible=True)
    # A model can trace the annotated panel and count from the left edge of the image.
    # Both panels show the same window, so that is the same drawing one panel further on.
    shifted = [{"x": c["x"] + 440 + GAP, "y": c["y"]} for c in corners]
    result = drawn(corrected_outline=[{"points": shifted}, {"points": shifted[::-1]}])
    assert [outline.points for outline in result.corrected_outline] == [
        [(1360, 855), (1470, 965), (1415, 882.5)],
        [(1415, 882.5), (1470, 965), (1360, 855)],
    ]
    # An outline across both panels, in the gap or beyond the image is not one of either.
    for stray in (
        [{"points": shifted}, {"points": corners}],
        [{"points": [*shifted, {"x": 440 + GAP - 0.5, "y": 10}]}],
        [{"points": [*shifted, {"x": 2 * 440 + GAP + 0.5, "y": 10}]}],
        [{"points": [*shifted, {"x": 500, "y": 441}]}],
    ):
        result = drawn(corrected_outline=stray)
        assert result == SliceAdvice(verdict="needs_correction", issues=["leak"], visible=True)
    # Nothing is drawn where the model sees no label, or on a picture that it calls correct.
    result = drawn(
        label_visible=False, problems=["absent_here"], corrected_outline=[{"points": corners}]
    )
    assert result == SliceAdvice(verdict="needs_correction", issues=["absent_here"], visible=False)
    result = drawn(verdict="correct", problems=[], corrected_outline=[{"points": corners}])
    assert result == SliceAdvice(verdict="looks_right", visible=True)
    # A picture without an annotation is described as one, and can be correct as it is.
    empty = MaskSlice(view.image, np.zeros_like(view.mask), view.box, True, "axial")
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        text = json.dumps({**GOOD, "label_visible": False})
        return httpx.Response(200, json=reply("openai-chat-polygons", text))

    answer_with(monkeypatch, respond)
    result = RemoteMaskReviewer().review(empty, LIVER, "", vision_model())
    assert result == SliceAdvice(verdict="looks_right", note=GOOD["explanation"], visible=False)
    _, question, _, encoded = sent("openai-chat-polygons", bodies[0])
    assert json.loads(question)["annotation_present"] is False
    plain, annotated, _ = panels(encoded[0])
    assert plain.shape == (440, 440, 3) and (plain == annotated).all()
    # A picture is correct when the label and its annotation are there together or not at
    # all. A label seen on a picture without an annotation is no pass.
    answer_with(
        monkeypatch,
        lambda _: httpx.Response(200, json=reply("openai-chat-polygons", json.dumps(GOOD))),
    )
    result = RemoteMaskReviewer().review(empty, LIVER, "", vision_model())
    assert result == SliceAdvice(verdict="cannot_tell", reason=INVALID)
    seen = {**FLAGGED, "problems": ["not_annotated"]}
    answer_with(
        monkeypatch,
        lambda _: httpx.Response(200, json=reply("openai-chat-polygons", json.dumps(seen))),
    )
    result = RemoteMaskReviewer().review(empty, LIVER, "", vision_model())
    assert result == SliceAdvice(verdict="needs_correction", issues=["not_annotated"], visible=True)


@pytest.mark.parametrize("status", [302, 400, 401, 403, 404, 408, 429, 500, 503])
def test_a_failing_service_gives_no_answer_and_is_not_echoed(monkeypatch, status):
    requests = []

    def respond(request):
        requests.append(request.url.host)
        return httpx.Response(
            status, text="secret-body", headers={"location": "https://elsewhere.test/v1"}
        )

    answer_with(monkeypatch, respond)
    with pytest.raises(Unanswered) as error:
        RemoteMaskReviewer().review(slice_view(), LIVER, "", vision_model())
    assert error.value.status == 502 and f"HTTP {status}" in str(error.value)
    assert "secret" not in str(error.value) and "vision.test" not in str(error.value)
    # A service that says to wait, or that failed, can answer the next picture. One that
    # refuses the credential or the request, or points elsewhere, would refuse it too.
    assert error.value.lasting is (status not in {408, 429, 500, 503})
    # A redirect is not followed: the picture goes to the configured service only.
    assert requests == ["vision.test"]


def test_a_request_is_refused_before_anything_is_sent(monkeypatch):
    for failure in (httpx.ConnectError, httpx.ReadTimeout):

        def unreachable(request, failure=failure):
            raise failure("no answer", request=request)

        answer_with(monkeypatch, unreachable)
        with pytest.raises(Unanswered, match="request to the vision model failed") as error:
            RemoteMaskReviewer().review(slice_view(), LIVER, "", vision_model())
        assert error.value.status == 502 and not error.value.lasting
    answer_with(monkeypatch, lambda _: pytest.fail("a request was sent"))
    # What is wrong before a request is not an unanswered slice: the check stops on it.
    with pytest.raises(DomainError, match="explicit vision model") as error:
        RemoteMaskReviewer().review(slice_view(), LIVER, "", vision_model(model=None))
    assert not isinstance(error.value, Unanswered)
    for view in (
        MaskSlice(np.zeros((8, 8, 4), np.float32), np.ones((8, 8), bool), (0, 0, 7, 7)),
        MaskSlice(np.zeros((8, 8, 1), np.float32), np.ones((8, 9), bool), (0, 0, 7, 7)),
        MaskSlice(np.zeros((8, 8), np.float32), np.ones((8, 8), bool), (0, 0, 7, 7)),
    ):
        with pytest.raises(DomainError, match="grayscale or RGB") as error:
            RemoteMaskReviewer().review(view, LIVER, "", vision_model())
        assert not isinstance(error.value, Unanswered)


def test_the_window_is_the_label_with_a_margin_and_no_more():
    view = slice_view()
    rows, columns = window(view)
    # A 20×30 label: a square of its longer side plus the margin, cut at the picture's edge.
    assert (rows.start, rows.stop) == (0, 60)
    assert (columns.start, columns.stop) == (0, 80)
    big = MaskSlice(
        np.zeros((2000, 3000, 1), np.float32), np.zeros((2000, 3000), bool), (900, 1400, 919, 1429)
    )
    rows, columns = window(big)
    assert rows.stop - rows.start == columns.stop - columns.start == 30 + 2 * 40
    assert rows.start <= 900 - 40 and rows.stop > 919 + 40
    assert columns.start == 1400 - 40 and columns.stop == 1430 + 40
    corner = MaskSlice(big.image, big.mask, (0, 0, 9, 9))
    rows, columns = window(corner)
    assert (rows.start, columns.start) == (0, 0) and rows.stop == columns.stop == 10 + 2 * 40
    # A small window is enlarged by a whole factor and a large one is reduced, so that the
    # two panels and the gap between them stay one image of a moderate size.
    plain, annotated, _ = panels(mask_review.picture(corner))
    assert plain.shape == annotated.shape == (90 * 4, 90 * 4, 3)
    wide = MaskSlice(big.image, big.mask, (0, 0, 1999, 2999))
    pair = Image.open(io.BytesIO(mask_review.picture(wide)))
    assert pair.size == (2 * mask_review.LARGEST_SIDE + GAP, 512)
    assert json.loads(mask_review.question(wide, LIVER, ""))["width"] == mask_review.LARGEST_SIDE


def test_a_volume_slice_is_shown_at_the_contrast_of_the_label_and_what_is_near_it():
    def shades(air, tissue, own):
        image = np.full((200, 200, 1), air, np.float32)  # Far from the label.
        image[60:140, 60:140] = tissue  # Around the label.
        image[90:110, 90:110] = own  # The label's own tissue.
        image[0:20, 0:20] = 3000  # Metal in a corner of the slice.
        mask = np.zeros((200, 200), bool)
        mask[90:110, 90:110] = True
        view = MaskSlice(image, mask, (90, 90, 109, 109), True, "axial")
        plain = panels(mask_review.picture(view))[0][..., 0]
        rows, columns = window(view)
        scale = plain.shape[0] // (rows.stop - rows.start)
        # One spot far from the label, one in the tissue around it and one in the label.
        return [
            int(plain[(spot - rows.start) * scale + 1, (spot - columns.start) * scale + 1])
            for spot in (rows.start, 80, 100)
        ]

    # CT, where the slice holds air: soft tissue is shown at the abdominal window, from
    # -150 to 250 Hounsfield units, whatever else is on the slice.
    assert shades(-1000, 40, 90) == [0, 121, 153]
    # A label that is not soft tissue, and a volume that is not CT, are shown between the
    # intensities near the label. The whole range would leave tissue and label alike.
    for air, tissue, own in ((-1000, -700, -850), (0, 1040, 1090)):
        far, around, label = shades(air, tissue, own)
        assert abs(label - around) > 100 and far in {0, 255}
    # A 2D image is sent as it is stored.
    flat = slice_view(volume=False)
    colours = panels(mask_review.picture(flat))[0]
    rows, columns = window(flat)
    expected = np.clip(flat.image[rows, columns] * 255, 0, 255).astype(np.uint8)
    scale = colours.shape[0] // expected.shape[0]
    drift = colours[::scale, ::scale].astype(int) - expected.astype(int)
    assert scale == 4 and np.abs(drift[1:-1, 1:-1]).max() <= 4


def test_a_few_slices_are_the_largest_and_the_quarters_and_flags_take_the_quarters():
    sizes = np.zeros(40, np.int64)
    sizes[10:31] = [*range(1, 12), *range(10, 0, -1)]  # Slices 10 to 30, largest at 20.
    assert choose(sizes, "few") == [15, 20, 25]
    assert choose(sizes, "every") == list(range(10, 31))
    # Flagged slices take the places of the quarter slices. The largest stays.
    assert choose(sizes, "few", [12]) == [12, 15, 20]
    assert choose(sizes, "few", [12, 28]) == [12, 20, 28]
    assert choose(sizes, "few", [11, 12, 13, 14, 29]) == [11, 20, 29]
    assert choose(sizes, "few", [20, 20, 12]) == [12, 15, 20]
    # A flag on a slice without the label, or outside the volume, has nothing to outline.
    assert choose(sizes, "few", [5, 35, 99, -1]) == [15, 20, 25]
    assert choose(sizes, "every", [5, 12]) == list(range(10, 31))
    # A label on three slices or fewer is looked at whole, and an empty label not at all.
    short = np.zeros(40, np.int64)
    short[[3, 9]] = 5
    assert choose(short, "few", [9]) == [3, 9]
    assert choose(np.zeros(40, np.int64), "few") == choose(np.zeros(40, np.int64), "every") == []
    # Equal sizes do not send one slice twice.
    even = np.zeros(12, np.int64)
    even[2:10] = 7
    assert choose(even, "few") == [2, 4, 7]
    # The two slices at each end of a label are named for a person, whatever is sent.
    assert ends(sizes) == [10, 11, 29, 30] and ends(even) == [2, 3, 8, 9]
    assert ends(short) == [3, 9] and ends(np.zeros(40, np.int64)) == []
    gapped = np.zeros(12, np.int64)
    gapped[[1, 2, 3, 7]] = 4
    assert ends(gapped) == [1, 2, 3, 7]
    mask = np.zeros((6, 5, 4), np.uint8)
    mask[1:3, 1:4, 2] = 7
    mask[0, 0, 3] = 9
    table = areas(mask)
    assert table.shape == (4, 256) and table[2, 7] == 6 and table[3, 9] == 1
    assert table[:, 0].tolist() == [30, 30, 24, 29]
    assert areas(np.ones((3, 2), np.uint8)).tolist() == [[0, 6, *[0] * 254]]
    with pytest.raises(DomainError):
        areas(np.zeros((2, 2, 2), np.float32))


def marked_volume():
    """A volume with one bright voxel per corner of slice 1, to see where each one lands."""
    volume = np.zeros((4, 5, 3, 1), np.float32)
    mask = np.zeros((4, 5, 3), np.uint8)
    mask[1:3, 1:4, 1] = 1
    volume[0, 0, 1, 0], volume[3, 0, 1, 0], volume[0, 4, 1, 0] = 1, 2, 3
    return volume, mask


def corners(view):
    plane = view.image[..., 0]
    return {int(plane[r, c]): (r, c) for r in (0, -1) for c in (0, -1) if plane[r, c]}


def test_a_slice_is_laid_out_as_a_radiologist_reads_it():
    volume, mask = marked_volume()
    # Right, anterior, superior: voxel 0 is the patient's left-most... no, right-most minimum.
    ras = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    case = Case(volume, mask, ras)
    assert case.name == "axial"
    view = case.view(1, 1)
    assert view.volume and view.layout == "axial" and view.image.shape == (5, 4, 1)
    # I grows to the patient's left of the picture's left edge: the largest I is image-left,
    # and the largest J (anterior) is at the top.
    assert corners(view) == {1: (-1, -1), 2: (-1, 0), 3: (0, -1)}
    # The label's box is where the label lies in the whole case, as it is laid out.
    assert view.box == (1, 1, 3, 2) and view.mask.sum() == 6
    assert view.mask[view.box[0] : view.box[2] + 1, view.box[1] : view.box[3] + 1].all()
    # Left, posterior, superior, as DICOM stores a head-first supine scan.
    lps = [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert corners(Case(volume, mask, lps).view(1, 1)) == {1: (0, 0), 2: (0, -1), 3: (-1, 0)}
    # K runs anterior: a coronal slice, superior at the top and right on the image's left.
    coronal = [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    case = Case(volume, mask, coronal)
    assert case.name == "coronal"
    assert corners(case.view(1, 1)) == {1: (-1, -1), 2: (-1, 0), 3: (0, -1)}
    # K runs to the right: a sagittal slice, superior at the top and anterior on the left.
    sagittal = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    case = Case(volume, mask, sagittal)
    assert case.name == "sagittal"
    assert corners(case.view(1, 1)) == {1: (-1, -1), 2: (-1, 0), 3: (0, -1)}
    # Without a direction for every axis the slice is shown as it is stored, unnamed.
    oblique = [[0.7, -0.7, 0, 0], [0.7, 0.7, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    for affine in (oblique, None, [[float("nan")] * 4] * 4, [[0.0] * 4] * 4):
        name, orientation = layout(affine)
        assert name == "" and not orientation.transpose
        assert not orientation.flip_rows and not orientation.flip_columns
    plain = Case(volume, mask, oblique).view(1, 1)
    assert plain.layout == "" and corners(plain) == {1: (0, 0), 2: (-1, 0), 3: (0, -1)}
    # Every slice of a label is shown through one window: where the label lies in the case.
    moving = np.zeros_like(mask)
    moving[0, 0, 0] = moving[3, 4, 2] = 1
    case = Case(volume, moving, oblique)
    first, last = case.view(1, 0), case.view(1, 2)
    assert first.box == last.box == (0, 0, 3, 4)
    assert first.mask.sum() == last.mask.sum() == 1 and first.mask[0, 0] and last.mask[3, 4]
    with pytest.raises(DomainError):
        case.view(1, 3)
    with pytest.raises(DomainError):
        case.view(2, 1)
    with pytest.raises(DomainError):
        Case(volume, mask[:, :, :2], ras)
    flat = Case(np.zeros((6, 7, 3), np.float32), np.eye(6, 7, dtype=np.uint8), None)
    view = flat.view(1, None)
    assert not view.volume and view.box == (0, 0, 5, 5) and view.image.shape == (6, 7, 3)


# ---------------------------------------------------------------------------------------
# The check as a person runs it: preview, approval, a background job and its advice.
# ---------------------------------------------------------------------------------------


def generate(client, prefix, setup, limit=2, **options):
    body = {
        "task": "prepare",
        "options": {"model_ids": [setup["baseline_id"]], "limit": limit, **options},
    }
    plan = client.post(prefix + "/agents/preview", body)
    job = client.post(prefix + "/agents/run", {"request": body, "fingerprint": plan["fingerprint"]})
    return client.wait(job["id"])


def add_checker(service, project_id, name="Checker", provider="openai-chat-polygons"):
    model = ModelRecord(
        project_id=project_id,
        name=name,
        provider=provider,
        label_ids=[0],
        config={"url": "https://vision.test/v1/chat/completions", "model": "checker-1"},
    )
    with service.store.transaction() as session:
        session.insert(model)
    return model


def answering(monkeypatch, answer=GOOD, *, hold=None, fail=None):
    """Stand in for the model. `hold` is the number of a call to hold until released, and
    `fail` gives the status with which some calls fail, by their number."""
    calls, waiting, release = [], Event(), Event()

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        if hold == len(calls):
            waiting.set()
            assert release.wait(30)
        if len(calls) in (fail or {}):
            return httpx.Response(fail[len(calls)], text="secret-body")
        text = answer(len(calls), body) if callable(answer) else answer
        return httpx.Response(200, json=reply("openai-chat-polygons", json.dumps(text)))

    answer_with(monkeypatch, respond)
    return calls, waiting, release


def check(client, prefix, proposal_ids, **settings):
    body = {"proposal_ids": proposal_ids, **settings}
    plan = client.post(prefix + "/generated-masks/check/preview", body)
    job = client.post(
        prefix + "/generated-masks/check",
        {"request": body, "fingerprint": plan["fingerprint"], "allow_remote": True},
    )
    return plan, job


def settled(http, job_id, done):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = http.get(f"/api/jobs/{job_id}").json()
        if done(job):
            return job
        time.sleep(0.02)
    pytest.fail(f"The job did not settle: {job}")


def records(service, project_id):
    """Every stored record of a project except jobs and their logs."""
    with service.store.reading() as session:
        rows = session.connection.execute(
            "SELECT kind, id, data FROM records WHERE project_id=? "
            "AND kind NOT IN ('Job', 'JobLog') ORDER BY kind, id",
            (project_id,),
        ).fetchall()
    return [tuple(row) for row in rows]


def test_preview_counts_what_would_leave_and_nothing_leaves_unapproved(
    http, client, seeded, monkeypatch
):
    setup, _ = seeded
    service = http.app.state.services
    prefix = "/api/projects/" + setup["project_id"]
    batch = generate(client, prefix, setup)
    body = {"proposal_ids": batch["proposal_ids"]}
    calls, _, _ = answering(monkeypatch)
    # Without a hosted vision model the person is told what to do.
    assert client.get(prefix + "/agents")["checkers"] == []
    missing = http.post(prefix + "/generated-masks/check/preview", json=body)
    assert missing.status_code == 422 and missing.json()["detail"] == mask_checks.NO_MODEL
    assert "Models → Add model → Use a hosted vision model" in mask_checks.NO_MODEL
    local = http.post(
        prefix + "/generated-masks/check/preview", json=body | {"model_id": setup["baseline_id"]}
    )
    assert local.status_code == 422 and "hosted vision model" in local.text
    model = add_checker(service, setup["project_id"])
    assert client.get(prefix + "/agents")["checkers"] == [model.id]
    plan = client.post(prefix + "/generated-masks/check/preview", body)
    assert plan == {
        "fingerprint": plan["fingerprint"],
        "cases": 2,
        "slices": 12,
        "images": 12,
        "labels": ["Region A", "Region B"],
        "model_id": model.id,
        "model": "Checker",
        "destination": "vision.test",
        "remote": True,
        "empty": 0,
        # Nothing is corrected unless it is asked for, and this project has no local model.
        "correctors": [],
        "no_corrector": mask_corrections.needed(
            [service.store.get(Asset, asset_id) for asset_id in batch["asset_ids"]]
        ),
        "corrector_id": None,
        "corrector": None,
        "second": 0,
    }
    assert plan["no_corrector"] == (
        "Correcting flagged slices needs a local model that takes a box on a slice: "
        "SAM 2.1, MedSAM2 or nnInteractive. None is set up in this project for the selected "
        "cases."
    )
    # The preview is repeatable, and it changes with what would be sent.
    assert client.post(prefix + "/generated-masks/check/preview", body) == plan
    every = client.post(prefix + "/generated-masks/check/preview", body | {"slices": "every"})
    assert every["slices"] > plan["slices"] and every["fingerprint"] != plan["fingerprint"]
    one = client.post(
        prefix + "/generated-masks/check/preview", {"proposal_ids": batch["proposal_ids"][:1]}
    )
    assert (one["cases"], one["slices"], one["images"]) == (1, 6, 6)
    run = {"request": body, "fingerprint": plan["fingerprint"]}
    refused = http.post(prefix + "/generated-masks/check", json=run)
    assert refused.status_code == 422
    assert refused.json()["detail"] == (
        "Confirm remote processing before sending images to these models."
    )
    changed = http.post(
        prefix + "/generated-masks/check",
        json=run | {"fingerprint": every["fingerprint"], "allow_remote": True},
    )
    assert changed.status_code == 409
    assert changed.json()["detail"] == (
        "The plan changed. Review the current cases and prediction count."
    )
    # A plan confirmed before the project changed is not the plan any more.
    project = client.get(prefix)
    client.request(
        "PATCH",
        prefix,
        {
            "name": project["name"],
            "instructions": project["instructions"],
            "structure_guide": {"1": "Include the whole of Region A."},
            "base_version": project["version"],
        },
    )
    stale = http.post(prefix + "/generated-masks/check", json=run | {"allow_remote": True})
    assert stale.status_code == 409
    assert not calls and not [j for j in client.get(prefix + "/jobs") if j["kind"] == "mask_check"]
    plan, job = check(client, prefix, batch["proposal_ids"])
    result = client.wait(job["id"])
    assert result["sent"] == {
        "purpose": "mask_check",
        "model_id": model.id,
        "model": "Checker",
        "model_ref": "checker-1",
        "destination": "vision.test",
        "cases": 2,
        "slices": 12,
        "images": 12,
    }
    assert result["planned"] == result["answered"] == len(calls) == plan["slices"] == 12
    assert all(len(sent("openai-chat-polygons", call)[3]) == 1 for call in calls)
    # The label's guide goes with its own label only.
    guides = [json.loads(sent("openai-chat-polygons", call)[1]) for call in calls]
    assert {(g["label"], g["guide"]) for g in guides} == {
        ("Region A", "Include the whole of Region A."),
        ("Region B", ""),
    }
    assert all(g["picture"] == LAYOUTS["axial"] for g in guides)
    assert [c["proposal_id"] for c in result["checks"]] == batch["proposal_ids"]
    assert all(c["planned"] == len(c["advice"]) == 6 for c in result["checks"])
    stored = service.store.get(Job, job["id"])
    assert stored.kind == "mask_check" and stored.request["plan"] == plan
    assert stored.request["asset_ids"] == batch["asset_ids"]
    # Nothing in the job names a file or holds an image: only identifiers and counts.
    names = [a["name"] for a in client.get(prefix + "/assets")]
    text = json.dumps([stored.request, stored.result])
    assert not any(name in text for name in names) and not re.search(r"[0-9a-f]{64}\.npy", text)
    logs = [entry["message"] for entry in client.get(f"/api/jobs/{job['id']}/logs")["entries"]]
    assert logs[0] == "Mask check queued." and logs[-1] == "Mask check completed."
    assert "Sending up to 12 slices of 2 cases to Checker at vision.test." in logs
    # The same confirmation is not sent twice.
    again = {"request": body, "fingerprint": plan["fingerprint"], "allow_remote": True}
    first = http.post(
        prefix + "/generated-masks/check", json=again, headers={"Idempotency-Key": "k"}
    )
    second = http.post(
        prefix + "/generated-masks/check", json=again, headers={"Idempotency-Key": "k"}
    )
    assert first.status_code == second.status_code == 202
    assert first.json()["id"] == second.json()["id"]
    client.wait(first.json()["id"])
    assert len(calls) == 24


def test_the_slices_sent_are_the_ones_chosen_and_never_more(http, client, seeded, monkeypatch):
    setup, _ = seeded
    service = http.app.state.services
    prefix = "/api/projects/" + setup["project_id"]
    batch = generate(client, prefix, setup)
    add_checker(service, setup["project_id"])
    calls, _, _ = answering(monkeypatch)
    masks = [
        service.artifacts.array(service.store.get(Proposal, proposal).mask_key)
        for proposal in batch["proposal_ids"]
    ]
    flags = [
        {
            issue["label_id"]: [finding["index"] for finding in issue["findings"]]
            for issue in found["issues"]
        }
        for found in batch["checks"]
    ]
    # The first generated mask has shape flags and the second has none.
    assert flags[0] and not flags[1]
    _, job = check(client, prefix, batch["proposal_ids"])
    result = client.wait(job["id"])
    for mask, marked, found in zip(masks, flags, result["checks"], strict=True):
        table = areas(mask)
        got = {
            label: [a["index"] for a in found["advice"] if a["label_id"] == label]
            for label in (1, 2)
        }
        for label in (1, 2):
            sizes = table[:, label]
            largest = int(np.argmax(sizes))
            assert got[label] == choose(sizes, "few", marked.get(label, ()))
            assert len(got[label]) == 3 and largest in got[label]
            # The ends of the label are named for the person, though not all were sent.
            last = ends(sizes)
            assert {"label_id": label, "slices": last} in found["ends"]
            assert len(last) == 4 and not set(last) <= set(got[label])
            assert all(sizes[index] for index in got[label])
            # Flagged slices of the label take the other places.
            wanted = sorted({i for i in marked.get(label, []) if sizes[i]} - {largest})
            if wanted:
                assert {wanted[0], wanted[-1]} <= set(got[label])
    assert [entry["label_id"] for entry in result["checks"][0]["ends"]] == [1, 2]
    assert set(result["checks"][0]["advice"][0]) == {
        "verdict",
        "issues",
        "note",
        "reason",
        "visible",
        "label_id",
        "index",
    }
    # Every annotated slice: one request for each slice of each label, and no other.
    sent_before = len(calls)
    plan, job = check(client, prefix, batch["proposal_ids"][1:], slices="every")
    result = client.wait(job["id"])
    table = areas(masks[1])
    occupied = {label: np.flatnonzero(table[:, label]).tolist() for label in (1, 2)}
    assert plan["slices"] == sum(map(len, occupied.values())) == len(calls) - sent_before
    assert plan["images"] == plan["slices"] == result["sent"]["images"]
    advice = result["checks"][0]["advice"]
    assert [(a["label_id"], a["index"]) for a in advice] == [
        (label, index) for label in (1, 2) for index in occupied[label]
    ]
    # One check has a ceiling, stated before anything is sent.
    monkeypatch.setattr(mask_checks, "MAX_SLICES", 10)
    over = http.post(
        prefix + "/generated-masks/check/preview", json={"proposal_ids": batch["proposal_ids"]}
    )
    assert over.status_code == 422 and "sends at most 10" in over.text
    assert len(calls) == sent_before + plan["slices"]
    # A plan is its exact slices: as many other slices of the same mask are another plan.
    one = {"proposal_ids": batch["proposal_ids"][1:]}
    plan = client.post(prefix + "/generated-masks/check/preview", one)
    edge = int(np.flatnonzero(table[:, 1])[0])
    assert edge not in choose(table[:, 1], "few")
    monkeypatch.setattr(mask_checks, "flagged", lambda *_: {batch["proposal_ids"][1]: {1: [edge]}})
    moved = client.post(prefix + "/generated-masks/check/preview", one)
    assert moved["slices"] == plan["slices"] and moved["fingerprint"] != plan["fingerprint"]
    stale = http.post(
        prefix + "/generated-masks/check",
        json={"request": one, "fingerprint": plan["fingerprint"], "allow_remote": True},
    )
    assert stale.status_code == 409 and stale.json()["detail"] == mask_checks.PLAN_CHANGED
    assert len(calls) == sent_before + result["sent"]["slices"]


def test_advice_is_not_a_decision_and_changes_nothing_a_reviewer_or_a_model_reads(
    http, client, seeded, monkeypatch
):
    setup, _ = seeded
    service = http.app.state.services
    project_id = setup["project_id"]
    prefix = "/api/projects/" + project_id
    batch = generate(client, prefix, setup)
    add_checker(service, project_id)
    # The most a model can say in favour of a mask, and against one.
    verdicts = [
        GOOD,
        {
            **FLAGGED,
            "problems": ["absent_here", "shifted"],
            "explanation": "Reject this mask.",
            "corrected_outline": [{"points": TRIANGLE}],
        },
    ]
    calls, _, _ = answering(monkeypatch, lambda number, _: verdicts[number % 2])
    before = records(service, project_id)
    files = sorted(path.name for path in service.artifacts.root.iterdir())
    generated = client.get(prefix + "/agents")["generated"]
    _, job = check(client, prefix, batch["proposal_ids"])
    result = client.wait(job["id"])
    assert len(calls) == 12 and result["answered"] == 12
    seen = {a["verdict"] for c in result["checks"] for a in c["advice"]}
    assert seen == {"looks_right", "needs_correction"}
    # The outline that the model drew is not kept: this check only gives advice.
    assert "corrected_outline" not in json.dumps(result) and '"points"' not in json.dumps(result)
    # Not one record of the project changed, and no mask or image was written.
    assert records(service, project_id) == before
    assert sorted(path.name for path in service.artifacts.root.iterdir()) == files
    assert client.get(prefix + "/agents")["generated"] == generated
    for proposal_id in batch["proposal_ids"]:
        proposal = service.store.get(Proposal, proposal_id)
        asset = service.store.get(Asset, proposal.asset_id)
        assert proposal.status == "pending"
        assert asset.revision == 0 and asset.annotation_id is None
    assert service.store.list(Annotation, project_id) == []
    assert service.store.list(ReviewDecision, project_id) == []
    assert client.get(prefix + "/decisions") == []
    # Nothing is ready to export or train on because a model said a mask looks right.
    assert http.post(prefix + "/snapshots").status_code == 422
    # The person still submits the mask themselves, and it still awaits a review decision.
    submitted = client.post(
        prefix + "/generated-masks/review",
        {
            "project_version": client.get(prefix)["version"],
            "targets": [{"proposal_id": batch["proposal_ids"][0], "draft_id": None}],
        },
    )
    annotation = service.store.get(Annotation, submitted[0])
    assert annotation.proposal_id == batch["proposal_ids"][0]
    assert service.store.list(ReviewDecision, project_id) == []
    # A submitted mask is no longer a generated mask: it cannot be checked again.
    gone = http.post(
        prefix + "/generated-masks/check/preview",
        json={"proposal_ids": batch["proposal_ids"][:1]},
    )
    assert gone.status_code == 409 and gone.json()["detail"] == mask_checks.CHANGED


def test_only_the_check_itself_knows_its_advice():
    """No export, training, evaluation or review code reads a mask check or its contracts."""
    root = Path(mask_checks.__file__).parent
    allowed = {
        "mask_checks.py",  # The check.
        "mask_corrections.py",  # The correction a person can ask for with it.
        "slice_views.py",  # Its pictures.
        "agent_api.py",  # Its two routes and the list of models that can check.
        "access.py",  # Who may ask.
        "auth.py",  # Who may cancel.
        "jobs.py",  # Its name in the log.
        "service.py",  # Where it is constructed.
    }
    words = re.compile(
        r"mask_checks?\b|generated-masks/check|label_work|CheckedSlice|SliceAdvice|MaskReviewer"
        r"|\.reviewers\b|slice_views"
    )
    readers = {
        str(path.relative_to(root)) for path in root.rglob("*.py") if words.search(path.read_text())
    }
    # The first annotation of a label shares how a slice is laid out and what an
    # unanswered request is. It reads no advice.
    readers -= {"first_annotation.py"}
    # New label starts the check and counts what it found. Advice decides one thing
    # there and nowhere else: in a check that New label started with a manager's
    # auto-accept setting on, a training case whose every slice passed is accepted.
    # tests/test_label_agent.py holds that rule and each of its refusals.
    assert readers == allowed | {"models/service.py", "label_agent.py"}
    # The contracts carry no field that a review, an export or a training set reads.
    assert not {"status", "decision", "accepted", "annotation_id"} & set(SliceAdvice.model_fields)


def test_edited_masks_other_roles_and_other_kinds_are_refused(http, client, seeded, monkeypatch):
    setup, assets = seeded
    service = http.app.state.services
    project_id = setup["project_id"]
    prefix = "/api/projects/" + project_id
    preview = prefix + "/generated-masks/check/preview"
    batch = generate(client, prefix, setup, limit=3)
    a, b, c = batch["proposal_ids"]
    add_checker(service, project_id)
    calls, _, _ = answering(monkeypatch)

    def refused(proposal_ids, status, detail=None):
        body = {"proposal_ids": proposal_ids}
        response = http.post(preview, json=body)
        assert response.status_code == status, response.text
        if detail:
            assert response.json()["detail"] == detail
        run = http.post(
            prefix + "/generated-masks/check",
            json={"request": body, "fingerprint": "0" * 64, "allow_remote": True},
        )
        assert run.status_code == status, run.text

    # An unedited copy opened in a viewer is still the generated mask.
    copy = client.post(f"/api/proposals/{b}/start-draft")
    assert copy["prepared"]
    assert client.post(preview, {"proposal_ids": [a, b]})["cases"] == 2
    url = "/api/assets/" + copy["asset_id"]
    content = bytearray(http.get(url + "/drafts/" + copy["id"] + "?mode=annotation").content)
    content[0] = 0 if content[0] else 1
    saved = http.post(
        url + "/mask-draft?mode=annotation&base_revision=0",
        content=bytes(content),
        headers={"X-Draft-Owner": copy["user_id"], "X-Draft-Version": copy["id"]},
    ).json()
    assert not saved["prepared"]
    refused([a, b], 422, "Saved edits are not checked. The check reads the generated mask.")
    refused([a, a], 422, "Select each mask once.")
    refused(["missing"], 409, mask_checks.CHANGED)
    refused([], 422)
    # Another project's mask is not described, whatever it is.
    other = client.post("/api/projects", {"name": "Another project"})
    elsewhere = f"/api/projects/{other['id']}/generated-masks/check/preview"
    assert http.post(elsewhere, json={"proposal_ids": [a]}).status_code in {409, 422}
    assert mask_checks.UNSUPPORTED not in http.post(elsewhere, json={"proposal_ids": [a]}).text
    # Whole slides and video are refused with a sentence.
    proposal = service.store.get(Proposal, c)
    region = RegionProposal(
        project_id=project_id,
        asset_id=proposal.asset_id,
        base_revision=0,
        model_id=setup["baseline_id"],
        target="Region A",
        prompt="",
        slice=SliceScope(axis=2, index=0),
        bounds=[],
    )
    key = TrackKeyframe(frame=0, box=[0, 0, 4, 4])
    track = VideoTrackingProposal(
        project_id=project_id,
        asset_id="clip",
        request=VideoTrackingRequest(
            editor_id="editor",
            base_revision=0,
            client_id=None,
            label_id=1,
            seed=key,
            draft_signature="a" * 64,
        ),
        keyframes=[key],
    )
    with service.store.transaction() as session:
        session.insert(region)
        session.insert(track)
    sentence = "A mask check reads 2D images and volumes. Whole slides and video are not checked."
    refused([region.id], 422, sentence)
    refused([track.id], 422, sentence)
    asset = service.store.get(Asset, proposal.asset_id)
    with service.store.transaction() as session:
        session.update(
            asset.model_copy(update={"slide": SlideInfo(levels=[SlideLevel(width=40, height=48)])})
        )
    refused([c], 422, sentence)
    with service.store.transaction() as session:
        session.update(asset)
    assert client.post(preview, {"proposal_ids": [c]})["cases"] == 1
    # A case held for evaluation is not offered for generated masks, and is not sent.
    held = next(item for item in assets if item["id"] == proposal.asset_id)
    with service.store.transaction() as session:
        reservation = EvaluationReservation(
            project_id=project_id, group_id=held["group_id"], image_keys=[]
        )
        session.insert(reservation)
    assert c not in client.get(prefix + "/agents")["generated"]
    refused([c], 409, mask_checks.CHANGED)
    with service.store.transaction() as session:
        session.connection.execute("DELETE FROM records WHERE id=?", (reservation.id,))
    # A reviewer may not send images or read advice plans. An annotator may.
    for name, role, status in (("reader", "reviewer", 403), ("editor", "annotator", 200)):
        account = {"username": name, "password": "test-password-1234"}
        client.post("/api/auth/login", {"username": "owner", "password": "test-password-1234"})
        who = client.post("/api/auth/users", account)
        client.request("PUT", prefix + "/members", {"user_id": who["id"], "roles": [role]})
        client.post("/api/auth/login", account)
        response = http.post(preview, json={"proposal_ids": [a]})
        assert response.status_code == status, response.text
        run = http.post(
            prefix + "/generated-masks/check",
            json={
                "request": {"proposal_ids": [a]},
                "fingerprint": "0" * 64,
                "allow_remote": True,
            },
        )
        assert run.status_code == (403 if role == "reviewer" else 409)
    assert not calls


def test_a_cancelled_check_keeps_what_it_sent_and_heard(http, client, seeded, monkeypatch):
    setup, _ = seeded
    service = http.app.state.services
    project_id = setup["project_id"]
    prefix = "/api/projects/" + project_id
    batch = generate(client, prefix, setup)
    add_checker(service, project_id)
    calls, waiting, release = answering(monkeypatch, hold=2)
    plan, job = check(client, prefix, batch["proposal_ids"])
    assert waiting.wait(30)
    # While the second slice is with the model, the job already counts it as sent.
    running = client.get(f"/api/jobs/{job['id']}")
    assert running["status"] == "running" and running["result"]["sent"]["slices"] == 2
    assert running["result"]["answered"] == 1
    assert running["progress_message"].startswith("Slice 2 of 12 · ")
    # A reviewer cannot stop it. Another annotator can, as with mask generation.
    accounts = {}
    for name, role in (("reader", "reviewer"), ("editor", "annotator")):
        accounts[role] = {"username": name, "password": "test-password-1234"}
        who = client.post("/api/auth/users", accounts[role])
        client.request("PUT", prefix + "/members", {"user_id": who["id"], "roles": [role]})
    client.post("/api/auth/login", accounts["reviewer"])
    assert http.post(f"/api/jobs/{job['id']}/cancel").status_code == 403
    client.post("/api/auth/login", accounts["annotator"])
    assert client.post(f"/api/jobs/{job['id']}/cancel")["status"] == "cancelled"
    client.post("/api/auth/login", {"username": "owner", "password": "test-password-1234"})
    release.set()
    stopped = settled(http, job["id"], lambda j: j["result"].get("answered") == 2)
    time.sleep(0.3)
    stopped = client.get(f"/api/jobs/{job['id']}")
    assert stopped["status"] == "cancelled" and len(calls) == 2
    result = stopped["result"]
    assert result["sent"]["slices"] == 2 and result["sent"]["images"] == 2
    assert result["sent"]["cases"] == 1
    assert (result["planned"], result["answered"]) == (plan["slices"], 2)
    assert [(c["planned"], len(c["advice"])) for c in result["checks"]] == [(6, 2)]
    assert service.store.get(Proposal, batch["proposal_ids"][0]).status == "pending"


def test_an_unanswered_slice_needs_a_look_and_a_service_that_is_down_stops_the_check(
    http, client, seeded, monkeypatch
):
    setup, _ = seeded
    service = http.app.state.services
    prefix = "/api/projects/" + setup["project_id"]
    batch = generate(client, prefix, setup)
    add_checker(service, setup["project_id"])
    unanswered = {
        "verdict": "cannot_tell",
        "issues": [],
        "note": "",
        "reason": "The model did not answer.",
        "visible": None,
    }

    def verdicts(result):
        return [[a["verdict"] for a in c["advice"]] for c in result["checks"]]

    # A slice that the service does not answer is listed for a person. The check goes on,
    # and failures that are not in a row do not stop it.
    calls, _, _ = answering(monkeypatch, fail={3: 500, 4: 429, 6: 503, 7: 408, 9: 500})
    _, job = check(client, prefix, batch["proposal_ids"])
    result = client.wait(job["id"])
    assert len(calls) == 12 and result["sent"]["slices"] == 12
    assert (result["planned"], result["answered"]) == (12, 7)
    assert verdicts(result) == [
        ["looks_right", "looks_right", "cannot_tell", "cannot_tell", "looks_right", "cannot_tell"],
        ["cannot_tell", "looks_right", "cannot_tell", "looks_right", "looks_right", "looks_right"],
    ]
    third = result["checks"][0]["advice"][2]
    assert third == unanswered | {"label_id": third["label_id"], "index": third["index"]}
    logs = [entry["message"] for entry in client.get(f"/api/jobs/{job['id']}/logs")["entries"]]
    assert "Finished: 7 of 12 slices answered." in logs
    assert sum("was not answered. The vision model's service returned HTTP" in m for m in logs) == 5
    assert "secret" not in json.dumps([result, logs])
    # Three in a row: the service is taken to be down and no more pictures are sent.
    calls, _, _ = answering(monkeypatch, fail={2: 500, 3: 503, 4: 500})
    _, job = check(client, prefix, batch["proposal_ids"])
    failed = settled(http, job["id"], lambda j: j["status"] == "failed")
    assert failed["error"] == (
        "The vision model's service returned HTTP 500. "
        "1 of 12 slices were answered before the check stopped."
    )
    assert len(calls) == 4 and "secret" not in json.dumps(failed)
    result = failed["result"]
    assert result["sent"]["slices"] == 4 and result["answered"] == 1
    assert verdicts(result) == [["looks_right", "cannot_tell", "cannot_tell", "cannot_tell"]]
    assert result["checks"][0]["planned"] == 6
    # A refused credential would be refused again: the check stops at once.
    calls, _, _ = answering(monkeypatch, fail={3: 401})
    _, job = check(client, prefix, batch["proposal_ids"])
    failed = settled(http, job["id"], lambda j: j["status"] == "failed")
    assert failed["error"] == (
        "The vision model's service returned HTTP 401. "
        "2 of 12 slices were answered before the check stopped."
    )
    assert len(calls) == 3
    assert verdicts(failed["result"]) == [["looks_right", "looks_right", "cannot_tell"]]
    assert service.store.get(Proposal, batch["proposal_ids"][0]).status == "pending"


def test_a_mask_that_changes_while_the_check_runs_is_not_sent(http, client, seeded, monkeypatch):
    setup, assets = seeded
    service = http.app.state.services
    project_id = setup["project_id"]
    prefix = "/api/projects/" + project_id
    batch = generate(client, prefix, setup)
    add_checker(service, project_id)
    calls, waiting, release = answering(monkeypatch, hold=1)
    _, job = check(client, prefix, batch["proposal_ids"])
    assert waiting.wait(30)
    # The second case is put aside for evaluation while the first is being checked.
    second = service.store.get(Proposal, batch["proposal_ids"][1])
    held = next(item for item in assets if item["id"] == second.asset_id)
    with service.store.transaction() as session:
        session.insert(
            EvaluationReservation(project_id=project_id, group_id=held["group_id"], image_keys=[])
        )
    release.set()
    result = client.wait(job["id"])
    assert len(calls) == 6 and result["sent"] == result["sent"] | {"cases": 1, "slices": 6}
    assert (result["planned"], result["answered"]) == (12, 6)
    assert [c["proposal_id"] for c in result["checks"]] == batch["proposal_ids"][:1]
    assert result["skipped"] == [{"asset_id": second.asset_id, "proposal_id": second.id}]
    logs = [entry["message"] for entry in client.get(f"/api/jobs/{job['id']}/logs")["entries"]]
    assert any("Nothing was sent." in line for line in logs)


def test_advice_leaves_with_the_case_it_was_about(http, client, seeded, monkeypatch):
    setup, _ = seeded
    service = http.app.state.services
    project_id = setup["project_id"]
    prefix = "/api/projects/" + project_id
    batch = generate(client, prefix, setup)
    add_checker(service, project_id)
    answering(monkeypatch)
    _, both = check(client, prefix, batch["proposal_ids"])
    client.wait(both["id"])
    _, single = check(client, prefix, batch["proposal_ids"][:1])
    client.wait(single["id"])
    removed, kept = batch["asset_ids"]
    proposal = service.store.get(Proposal, batch["proposal_ids"][0])
    assert proposal.asset_id == removed
    response = http.request(
        "DELETE",
        prefix + "/assets",
        json={"asset_ids": [removed]},
    )
    assert response.status_code < 300, response.text
    jobs = {job["id"]: job for job in client.get(prefix + "/jobs")}
    # The check of that case alone is gone, and the other keeps only the remaining case.
    assert single["id"] not in jobs
    remaining = jobs[both["id"]]
    assert [c["asset_id"] for c in remaining["result"]["checks"]] == [kept]
    assert remaining["request"]["asset_ids"] == [kept]
    assert remaining["request"]["proposal_ids"] == batch["proposal_ids"][1:]
    assert removed not in json.dumps(remaining) and proposal.id not in json.dumps(remaining)


def test_a_2d_image_is_one_picture_for_each_label(http, client, install_test_model, monkeypatch):
    project = client.post(
        "/api/projects",
        {
            "name": "Flat images",
            "labels": [
                {"id": 0, "name": "Background"},
                {"id": 1, "name": "Tissue"},
                {"id": 2, "name": "Nucleus"},
            ],
        },
    )
    service = http.app.state.services
    prefix = "/api/projects/" + project["id"]
    values = np.full((40, 56, 3), 26, np.uint8)  # 0.1, the model's background.
    values[6:30, 8:40] = 128  # 0.5: Tissue.
    values[12:20, 14:26] = 230  # 0.9: Nucleus.
    for name, pixels in (("flat.png", values), ("empty.png", np.full((40, 56, 3), 26, np.uint8))):
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, format="PNG")
        uploaded = http.post(
            prefix + "/assets/upload", params={"name": name}, content=stream.getvalue()
        )
        assert uploaded.status_code == 201, uploaded.text
    setup = {"baseline_id": install_test_model(service, project["id"], channels=3)}
    batch = generate(client, prefix, setup)
    add_checker(service, project["id"])
    calls, _, _ = answering(monkeypatch)
    plan, job = check(client, prefix, batch["proposal_ids"])
    # The mask without a label is counted and nothing of it is sent.
    assert (plan["cases"], plan["slices"], plan["images"], plan["empty"]) == (1, 2, 2, 1)
    assert plan["labels"] == ["Tissue", "Nucleus"]
    result = client.wait(job["id"])
    assert len(calls) == 2 and result["sent"]["cases"] == 1
    advice = result["checks"][0]["advice"]
    assert [(a["label_id"], a["index"]) for a in advice] == [(1, None), (2, None)]
    # A 2D image has no first and last slices to point a person at.
    assert result["checks"][0]["ends"] == []
    questions = [json.loads(sent("openai-chat-polygons", call)[1]) for call in calls]
    assert [q["label"] for q in questions] == ["Tissue", "Nucleus"]
    assert all(q["picture"] == mask_review.IMAGE_2D for q in questions)
    # The colours of the image are sent as they are, around the label.
    plain, annotated, _ = panels(sent("openai-chat-polygons", calls[1])[3][0])
    assert plain.shape == annotated.shape == (160, 224, 3) and (plain == 230).all(axis=-1).any()
    only_empty = http.post(
        prefix + "/generated-masks/check/preview", json={"proposal_ids": batch["proposal_ids"][1:]}
    )
    assert only_empty.status_code == 200 and only_empty.json()["slices"] == 0
    nothing = http.post(
        prefix + "/generated-masks/check",
        json={
            "request": {"proposal_ids": batch["proposal_ids"][1:]},
            "fingerprint": only_empty.json()["fingerprint"],
            "allow_remote": True,
        },
    )
    assert nothing.status_code == 422 and "nothing to check" in nothing.text
    assert len(calls) == 2


def test_a_check_of_one_picture_counts_one_slice(http, client, install_test_model, monkeypatch):
    project = client.post(
        "/api/projects",
        {
            "name": "One picture",
            "labels": [
                {"id": 0, "name": "Background"},
                {"id": 1, "name": "Tissue"},
                {"id": 2, "name": "Nucleus"},
            ],
        },
    )
    service = http.app.state.services
    prefix = "/api/projects/" + project["id"]
    values = np.full((40, 56, 3), 26, np.uint8)  # 0.1, the model's background.
    values[6:30, 8:40] = 128  # 0.5: Tissue, and no Nucleus.
    stream = io.BytesIO()
    Image.fromarray(values).save(stream, format="PNG")
    uploaded = http.post(
        prefix + "/assets/upload", params={"name": "flat.png"}, content=stream.getvalue()
    )
    assert uploaded.status_code == 201, uploaded.text
    setup = {"baseline_id": install_test_model(service, project["id"], channels=3)}
    batch = generate(client, prefix, setup, limit=1)
    add_checker(service, project["id"])
    answering(monkeypatch)
    plan, job = check(client, prefix, batch["proposal_ids"])
    assert (plan["cases"], plan["slices"]) == (1, 1)
    client.wait(job["id"])
    logs = [entry["message"] for entry in client.get(f"/api/jobs/{job['id']}/logs")["entries"]]
    assert "Finished: 1 of 1 slice answered." in logs
    # A refused credential stops the check before its one picture is answered.
    answering(monkeypatch, fail={1: 401})
    _, job = check(client, prefix, batch["proposal_ids"])
    failed = settled(http, job["id"], lambda j: j["status"] == "failed")
    assert failed["error"] == (
        "The vision model's service returned HTTP 401. "
        "0 of 1 slice was answered before the check stopped."
    )
