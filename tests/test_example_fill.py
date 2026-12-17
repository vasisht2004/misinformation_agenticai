"""Example chips fill the box. They do not start a check.

Check claim replays the pinned run when the box is still that
example. Extra spaces and line breaks still match. A changed word runs
the pipeline.
"""

from app.examples import LINK, PHOTO, TEXT
from app.theme import example_selected_css


def test_clicking_an_example_fills_the_box_and_leaves_the_result():
    from streamlit.testing.v1 import AppTest

    script = """
import streamlit as st
from app import streamlit_app as app
from app.examples import TEXT

app._init_state()
st.session_state["check_view"] = {"status": "done", "result": {"verdict": "True"}}
app._queue_example("Text", TEXT[4], 4)
st.session_state["saw_job"] = st.session_state.get("job")
st.session_state["saw_busy"] = bool(st.session_state.get("busy"))
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    assert at.session_state["saw_job"] is None
    assert at.session_state["saw_busy"] is False
    assert at.session_state["check_view"]["result"]["verdict"] == "True"
    assert at.session_state["pending_fill"]["text"] == TEXT[4]["input"]
    assert at.session_state["selected_example"] == {"mode": "Text", "index": 4}


def test_unchanged_example_replays_and_an_edit_runs_the_pipeline():
    from streamlit.testing.v1 import AppTest

    script = """
import streamlit as st
from app import streamlit_app as app
from app.examples import LINK, TEXT

def capture(job):
    st.session_state["captured"] = dict(job)

app._start_job = capture
app._init_state()

st.session_state["claim_text"] = TEXT[4]["input"]
app._submit_check("Text", None)
st.session_state["exact"] = dict(st.session_state["captured"])

st.session_state["claim_text"] = TEXT[4]["input"].replace("1935", "1934")
app._submit_check("Text", None)
st.session_state["edited"] = dict(st.session_state["captured"])

st.session_state["link_url"] = LINK[0]["input"]
app._submit_check("Link", None)
st.session_state["link"] = dict(st.session_state["captured"])
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    exact = at.session_state["exact"]
    assert exact["action"] == "replay"
    assert exact["thread_id"] == TEXT[4]["thread_id"]
    edited = at.session_state["edited"]
    assert edited["action"] == "check"
    assert "thread_id" not in edited
    assert "1934" in edited["text"]
    link = at.session_state["link"]
    assert link["action"] == "replay"
    assert link["thread_id"] == LINK[0]["thread_id"]


def test_spaces_and_line_breaks_still_replay_the_pinned_run():
    from streamlit.testing.v1 import AppTest

    script = """
import streamlit as st
from app import streamlit_app as app
from app.examples import TEXT

def capture(job):
    st.session_state["captured"] = dict(job)

app._start_job = capture
app._init_state()
claim = TEXT[4]["input"]
st.session_state["claim_text"] = "  " + claim.replace(" was ", "  was\\n") + " \\n"
app._submit_check("Text", None)
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    job = at.session_state["captured"]
    assert job["action"] == "replay"
    assert job["thread_id"] == TEXT[4]["thread_id"]


def test_a_changed_caption_does_not_replay_the_photo():
    from streamlit.testing.v1 import AppTest

    script = """
import streamlit as st
from app import streamlit_app as app
from app.examples import PHOTO, photo_path

def capture(job):
    st.session_state["captured"] = dict(job)

app._start_job = capture
app._init_state()
example = PHOTO[0]
st.session_state["example_image"] = photo_path(example["image"]).read_bytes()
st.session_state["caption_text"] = example["input"] + " today"
app._submit_check("Image", None)
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    job = at.session_state["captured"]
    assert job["action"] == "check"
    assert "thread_id" not in job


def test_selected_chip_css_is_a_teal_border():
    css = example_selected_css("example_Text_4")
    assert ".st-key-example_Text_4" in css
    assert "#0F766E" in css
    assert "border: 2px solid" in css
