"""Ask the Fleet, run with Streamlit's AppTest against a fake Databricks client (no network, no compute).

What is checked: a page load never touches Databricks; a question's rows are fetched as soon as Genie
has run the query, before its summary; the log insert is submitted without waiting; the daily count is
read once and then kept in memory; and only connection failures turn questions off.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import databricks.sdk
import pytest
import streamlit as st
from databricks.sdk.errors import DatabricksError
from databricks.sdk.service.dashboards import GenieGetMessageQueryResultResponse, GenieMessage
from databricks.sdk.service.sql import StatementResponse
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1]
APP = str(APP_DIR / "app.py")
sys.path.insert(0, str(APP_DIR))  # Streamlit puts the script's folder on the path when it runs the app
SECRETS = {"host": "https://example.cloud.databricks.com", "client_id": "id", "client_secret": "secret",
           "warehouse_id": "wh", "genie_space_id": "space"}
SQL = "SELECT fault_mode, mttf FROM fleet_engines GROUP BY ALL"


def rows(state="SUCCEEDED", data=(("HPC", "206.3"), ("HPC + fan", "247.3"))):
    if state != "SUCCEEDED":
        return StatementResponse.from_dict({"status": {"state": state, "error": {"message": "bad column"}}})
    return StatementResponse.from_dict({
        "status": {"state": "SUCCEEDED"},
        "manifest": {"schema": {"columns": [{"name": "fault_mode", "type_name": "STRING"},
                                            {"name": "mttf", "type_name": "DOUBLE"}]}},
        "result": {"data_array": [list(r) for r in data]}})


def query(statement_id):
    return {"attachment_id": "a1", "query": {"query": SQL, "description": "Mean time to failure by fault mode.",
                                             "statement_id": statement_id}}


TEXT = {"attachment_id": "t1", "text": {"content": "HPC degradation fails soonest."}}
SUGGEST = {"attachment_id": "q1", "suggested_questions": {"questions": ["Which dataset is hardest?"]}}

# One message as Genie's API reports it at each check: SQL written, warehouse, summary, done
NORMAL = [("SUBMITTED", []), ("ASKING_AI", []), ("PENDING_WAREHOUSE", [query("s1")]),
          ("ASKING_AI", [query("s1")]), ("COMPLETED", [query("s1"), TEXT, SUGGEST])]


class FakeClient:
    def __init__(self, script=NORMAL, results=None, used_today=0, start_error=None):
        self.script, self.results = script, results or {"s1": rows()}
        self.used_today, self.start_error = used_today, start_error
        self.statements, self.fetches, self.polls, self.queue = [], [], 0, []
        self.message = None
        self.current_user = SimpleNamespace(me=lambda: None)
        self.statement_execution = SimpleNamespace(execute_statement=self.execute_statement,
                                                   get_statement=self.get_statement)
        self.genie = SimpleNamespace(start_conversation=self.start_conversation, get_message=self.get_message,
                                     get_message_attachment_query_result=self.query_result)

    # Statement Execution API
    def execute_statement(self, statement, warehouse_id, parameters=None, row_limit=None, wait_timeout=None):
        self.statements.append((statement.split()[0] + (" COUNT" if "COUNT(*)" in statement else ""), wait_timeout))
        if "COUNT(*)" in statement:
            return StatementResponse.from_dict({
                "status": {"state": "SUCCEEDED"},
                "manifest": {"schema": {"columns": [{"name": "n", "type_name": "LONG"}]}},
                "result": {"data_array": [[str(self.used_today)]]}})
        return StatementResponse.from_dict({"statement_id": "x", "status": {"state": "PENDING"}})

    def get_statement(self, statement_id):
        raise AssertionError("no statement here should be waited on by polling")

    # Genie API
    def start_conversation(self, space_id, content):
        if self.start_error:
            raise self.start_error
        self.queue = list(self.script)
        return SimpleNamespace(conversation_id="c1", message_id="m1")

    def get_message(self, space_id, conversation_id, message_id):
        self.polls += 1
        status, attachments = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
        error = {"error": "Genie could not answer"} if status == "FAILED" else None
        self.message = GenieMessage.from_dict({"conversation_id": conversation_id, "message_id": message_id,
                                               "status": status, "attachments": attachments, "error": error})
        return self.message

    def query_result(self, space_id, conversation_id, message_id, attachment_id):
        statement_id = next(a.query.statement_id for a in self.message.attachments if a.query)
        self.fetches.append((self.message.status.value, statement_id))
        return GenieGetMessageQueryResultResponse(statement_response=self.results[statement_id])


@pytest.fixture
def fake(monkeypatch):
    """Install a fake client and start each test with empty caches (shared state lives in cache_resource)."""
    st.cache_resource.clear()
    holder = SimpleNamespace(client=FakeClient(), built=0)

    def build(**kwargs):
        holder.built += 1
        return holder.client
    monkeypatch.setattr(databricks.sdk, "WorkspaceClient", build)
    yield holder
    st.cache_resource.clear()


def load():
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["databricks"] = SECRETS
    return at.run()


def ask(at, question="What is the mean time to failure for each fault mode?"):
    return at.chat_input[0].set_value(question).run()


def page_text(at):
    return " ".join(e.value for e in [*at.markdown, *at.caption, *at.error, *at.warning, *at.info]
                    if isinstance(e.value, str))


def test_page_load_never_touches_databricks(fake):
    at = load()
    assert not at.exception
    assert fake.built == 0  # not even a login
    assert "Up to 50 questions a day" in page_text(at)


def test_rows_arrive_before_the_summary_and_the_log_is_not_waited_on(fake):
    at = ask(load())
    assert not at.exception
    c = fake.client
    # The rows were read while Genie was still writing its summary, and only once
    assert c.fetches == [("ASKING_AI", "s1")]
    assert c.polls == len(NORMAL)
    # First question of the day: the count is read (and waited on); the log insert is only submitted
    assert c.statements == [("SELECT COUNT", "50s"), ("INSERT", "0s")]
    text = page_text(at)
    assert "HPC degradation fails soonest." in text and "Mean time to failure by fault mode." in text
    assert "49 of 50 questions left today" in text and "9 of 10 left for you" in text
    assert at.tabs[0].dataframe[0].value.shape == (2, 2)
    assert at.code[0].value == SQL
    assert any(b.label == "Which dataset is hardest?" for b in at.button)


def test_later_questions_skip_the_count_and_warm_the_warehouse(fake):
    at = ask(ask(load()), "How many engines failed before 150 cycles?")
    assert not at.exception
    assert fake.client.statements == [("SELECT COUNT", "50s"), ("INSERT", "0s"), ("SELECT", "0s"), ("INSERT", "0s")]
    assert "48 of 50 questions left today" in page_text(at)
    assert len(at.tabs[0].dataframe) == 2


def test_rerunning_the_page_after_a_question_touches_nothing(fake):
    at = ask(load())
    before = (list(fake.client.statements), fake.client.polls, list(fake.client.fetches))
    at.run()
    assert (fake.client.statements, fake.client.polls, fake.client.fetches) == before


def test_shows_the_rows_of_the_query_genie_rewrote(fake):
    # Genie's first SQL fails; it writes a new query (new statement) and runs that instead
    fake.client = FakeClient(
        script=[("ASKING_AI", [query("s1")]), ("ASKING_AI", [query("s2")]), ("COMPLETED", [query("s2"), TEXT])],
        results={"s1": rows("FAILED"), "s2": rows(data=(("HPC", "1.0"), ("Fan", "2.0"), ("Both", "3.0")))})
    at = ask(load())
    assert not at.exception
    assert fake.client.fetches == [("ASKING_AI", "s1"), ("ASKING_AI", "s2")]
    assert at.tabs[0].dataframe[0].value.shape == (3, 2)


def test_a_question_genie_cannot_answer_does_not_turn_questions_off(fake):
    fake.client = FakeClient(script=[("ASKING_AI", []), ("FAILED", [])])
    at = ask(load())
    assert not at.exception
    text = page_text(at)
    assert "Something went wrong answering that question" in text
    assert "can't reach Databricks" not in text
    assert not at.chat_input[0].disabled


def test_a_connection_failure_turns_questions_off(fake):
    fake.client = FakeClient(start_error=DatabricksError("connection reset"))
    at = ask(load())
    assert not at.exception
    assert "can't reach Databricks" in page_text(at)
    assert at.chat_input[0].disabled
    # The next visitor sees the notice without the app trying Databricks again
    calls = list(fake.client.statements)
    again = load()
    assert "can't reach Databricks" in page_text(again) and fake.client.statements == calls


def test_daily_limit_stops_questions_before_genie(fake):
    fake.client = FakeClient(used_today=50)
    at = ask(load())
    assert not at.exception
    assert fake.client.polls == 0
    assert fake.client.statements == [("SELECT COUNT", "50s")]
    assert "The question limit has been reached" in page_text(at)
    assert at.chat_input[0].disabled
