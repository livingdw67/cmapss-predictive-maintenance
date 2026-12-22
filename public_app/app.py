# Ask the Fleet: public demo of the fleet reliability semantic layer, served from Databricks.
# Hosted on Streamlit Community Cloud. Visitors ask questions in plain English; a Databricks
# Genie space turns them into SQL against Unity Catalog metric views and runs it as a read-only
# service principal on the workspace's serverless SQL warehouse.
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

import altair as alt
import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.dashboards import MessageStatus
from databricks.sdk.service.sql import StatementParameterListItem, StatementState

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "streamlit_app"))
from report import METRIC_VIEWS, render_report  # noqa: E402
from modeling import render_modeling  # noqa: E402

REPO_URL = "https://github.com/livingdw67/cmapss-predictive-maintenance"
TOUR_URL = "https://claude.ai/artifact/Ai1U6EospZRsTgpSU9TxBL#tour"
QUESTION_LOG = "workspace.cmapss.demo_question_log"
# The Fleet report is served from a snapshot of the metric views (databricks/export_report_snapshot.py),
# so it keeps working when the Free Edition compute quota runs out; only questions use live compute
SNAPSHOT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_snapshot.json")
# Databricks Free Edition has a daily compute quota shared with the pipeline, so questions are capped
DAILY_LIMIT = 50
SESSION_LIMIT = 10
# Only a question touches Databricks; loading or rerunning the page never does. Any query wakes the
# serverless warehouse for its 10-minute auto-stop, and on 2026-11-05 a page rerunning every 5 minutes
# kept it on for 19 hours and used up the daily quota. After a failed connection, questions stay off
# for this long so later visitors see the notice without trying (and waking the warehouse) again.
RETRY_AFTER_FAILURE = timedelta(minutes=15)
MAX_QUESTION_CHARS = 300
MAX_ROWS = 1000
# The SDK's start_conversation_and_wait backs off 1, 2, 3... seconds between checks, so an answer ready
# at 12 s was only seen at ~17.5 s. Checking every half second costs a few cheap API calls, no compute.
POLL_SECONDS = 0.5
GENIE_TIMEOUT = timedelta(seconds=120)
RUNNING_QUERY = {MessageStatus.PENDING_WAREHOUSE, MessageStatus.EXECUTING_QUERY}
FINISHED = {MessageStatus.COMPLETED, MessageStatus.FAILED, MessageStatus.CANCELLED,
            MessageStatus.QUERY_RESULT_EXPIRED}
# PENDING_WAREHOUSE lasts about a second on a running warehouse; longer means it is starting up
WAREHOUSE_STARTING_AFTER = 4
SUGGESTIONS = [
    "What is the mean time to failure for each fault mode?",
    "Which dataset has the most variable engine life?",
    "How many engines failed before 150 cycles?",
    "Which engine lasted the longest, and for how many cycles?",
    "How much does HPC outlet temperature rise before failure in FD001?",
    "What share of cycles were flown within 15 cycles of failure?",
]
NUMERIC_TYPES = {"BYTE", "SHORT", "INT", "LONG", "FLOAT", "DOUBLE", "DECIMAL"}


class SetupError(Exception):
    """A configuration problem the app owner can fix; the message never contains secret values."""


class GenieFailed(Exception):
    """Genie answered but could not complete this question (a problem with the question, not the connection)."""


def secrets_problem():
    """What is wrong with the app's secrets, or None. Makes no network calls."""
    try:
        has_section = "databricks" in st.secrets
    except Exception:  # no secrets configured at all
        has_section = False
    if not has_section:
        return ("The app's secrets have no [databricks] section. Paste the secrets file "
                "into the app's Settings > Secrets on Streamlit Community Cloud.")
    cfg = st.secrets["databricks"]
    missing = [k for k in ("host", "client_id", "client_secret", "warehouse_id", "genie_space_id") if not cfg.get(k)]
    if missing:
        return f"The [databricks] secrets are missing: {', '.join(missing)}."
    return None


@st.cache_resource
def get_client():
    # Each step fails with its own message so a misconfigured deploy says what to fix
    problem = secrets_problem()
    if problem:
        raise SetupError(problem)
    cfg = st.secrets["databricks"]
    try:
        client = WorkspaceClient(host=cfg["host"], client_id=cfg["client_id"], client_secret=cfg["client_secret"])
        client.current_user.me()
        return client
    except Exception as e:
        raise SetupError(f"Databricks rejected the service principal login: {str(e)[:200]}")


def settings():
    return st.secrets["databricks"]


def to_df(response):
    """Statement Execution API response -> DataFrame, with numeric columns typed."""
    if response.status and response.status.state != StatementState.SUCCEEDED:
        error = response.status.error.message if response.status.error else response.status.state.value
        raise RuntimeError(error[:300])
    columns = response.manifest.schema.columns
    rows = response.result.data_array if response.result and response.result.data_array else []
    df = pd.DataFrame(rows, columns=[c.name for c in columns])
    for c in columns:
        if c.type_name and c.type_name.value in NUMERIC_TYPES:
            df[c.name] = pd.to_numeric(df[c.name])
    return df


def execute(sql, parameters=None, max_rows=None, wait=True):
    """Run a statement. With wait=False it is submitted and runs on without the caller waiting for it."""
    client = get_client()
    response = client.statement_execution.execute_statement(
        statement=sql, warehouse_id=settings()["warehouse_id"], parameters=parameters,
        row_limit=max_rows, wait_timeout="50s" if wait else "0s",
    )
    if not wait:
        return response
    # A cold warehouse can take longer than the 50-second synchronous wait
    while response.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(1)
        response = client.statement_execution.get_statement(response.statement_id)
    return response


def fetch(sql, max_rows=None):
    return to_df(execute(sql, max_rows=max_rows))


@st.cache_resource
def load_snapshot():
    with open(SNAPSHOT_FILE, encoding="utf-8") as f:
        return json.load(f)


def fetch_snapshot(sql):
    """The report's queries, answered from the metric-view results saved by export_report_snapshot.py."""
    result = load_snapshot()["queries"][sql]
    return pd.DataFrame(result["rows"], columns=result["columns"])


def questions_used_today():
    return int(fetch(f"SELECT COUNT(*) FROM {QUESTION_LOG} WHERE asked_at >= current_date()").iloc[0, 0])


@st.cache_resource
def shared_state():
    """Shared by every visitor: today's question count as last read, and the last connection failure."""
    return {"day": None, "used": None, "failed_at": None, "error": None}


def utc_today():
    # The question log counts from current_date() on the warehouse, which runs in UTC
    return datetime.now(timezone.utc).date()


def known_used_today():
    """Questions used today as of the last question asked, or None if nobody has asked one yet today."""
    state = shared_state()
    return state["used"] if state["day"] == utc_today() else None


def owner_detail(e):
    return str(e) if isinstance(e, SetupError) else f"{type(e).__name__}: {str(e)[:200]}"


def warm_up(client, warehouse_id):
    """Submit SELECT 1 without waiting, so a stopped warehouse starts while Genie is still writing SQL.
    Genie needs the warehouse a few seconds later anyway, so this adds no compute time."""
    try:
        client.statement_execution.execute_statement(statement="SELECT 1", warehouse_id=warehouse_id, wait_timeout="0s")
    except Exception:
        pass  # only a head start; Genie starts the warehouse itself if this fails


def ask(question, show=None):
    """Check the daily limit, then answer. Returns None when the question can't be asked."""
    state = shared_state()
    try:
        client = get_client()
        if state["day"] != utc_today():
            # First question today since the app started: read the count from the log once (this also
            # wakes the warehouse). After that this process counts questions itself, so later questions
            # skip a round trip to the warehouse before Genie starts.
            state["used"], state["day"] = questions_used_today(), utc_today()
        else:
            threading.Thread(target=warm_up, args=(client, settings()["warehouse_id"]), daemon=True).start()
    except Exception as e:
        state["failed_at"], state["error"] = time.time(), owner_detail(e)
        return None
    state["failed_at"] = None
    if state["used"] >= DAILY_LIMIT:
        return None
    state["used"] += 1  # counted before answering, so two visitors asking at once can't both take the last one
    record = answer(question, show)
    if record.pop("outage", False):
        state["failed_at"], state["error"] = time.time(), record.get("detail")
    return record


def log_question(question, status, sql, row_count, latency_ms):
    params = [
        StatementParameterListItem(name="session_id", value=st.session_state.session_id),
        StatementParameterListItem(name="question", value=question),
        StatementParameterListItem(name="status", value=status),
        StatementParameterListItem(name="generated_sql", value=sql),
        StatementParameterListItem(name="row_count", value=None if row_count is None else str(row_count), type="INT"),
        StatementParameterListItem(name="latency_ms", value=str(latency_ms), type="INT"),
    ]
    # Submitted without waiting: the visitor sees the answer while the insert finishes on the warehouse
    execute(f"INSERT INTO {QUESTION_LOG} (asked_at, session_id, question, status, generated_sql, row_count, latency_ms) "
            "VALUES (current_timestamp(), :session_id, :question, :status, :generated_sql, :row_count, :latency_ms)",
            parameters=params, wait=False)


def query_attachment(message):
    return next((a for a in message.attachments or [] if a.query and a.query.query), None)


def stage_text(status, has_rows, seconds_in_status):
    """What the visitor is waiting on, from Genie's message status."""
    if has_rows:
        return "Got the rows. Genie is writing a summary"
    if status == MessageStatus.PENDING_WAREHOUSE and seconds_in_status > WAREHOUSE_STARTING_AFTER:
        return "Starting the SQL warehouse, which sleeps when nobody is asking"
    if status in RUNNING_QUERY:
        return "Running the query"
    if status == MessageStatus.ASKING_AI:
        return "Genie is writing SQL"
    return "Genie is reading the metric views"


def auto_chart(df):
    # Bar chart when the answer is one label column and one number column
    if len(df) < 2 or len(df) > 40 or df.shape[1] != 2:
        return None
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric) != 1:
        return None
    value = numeric[0]
    label = next(c for c in df.columns if c != value)
    return alt.Chart(df).mark_bar(color="#5fc4c0", cornerRadiusEnd=3).encode(
        x=alt.X(f"{value}:Q", title=value.replace("_", " ").lower()),
        y=alt.Y(f"{label}:N", sort="-x", title=None),
        tooltip=[label, alt.Tooltip(f"{value}:Q", format=",.2f")],
    )


def answer(question, show=None):
    """Run one question end to end and return a record for the chat history.

    Genie runs the query, then spends ~5 more seconds writing a summary of the rows. The rows are fetched
    as soon as the query has run, so show(record, stage) can put the table on screen before the summary."""
    record = {"question": question, "text": "", "sql": None, "df": None, "suggestions": [], "error": None}
    start = time.time()
    status, row_count = "error", None
    try:
        client, space = get_client(), settings()["genie_space_id"]
        started = client.genie.start_conversation(space, question)
        conversation_id, message_id = started.conversation_id, started.message_id
        fetched = None  # which query's rows the record holds: Genie can rewrite a failed query and run it again
        last_status, status_since = None, time.time()
        while True:
            message = client.genie.get_message(space, conversation_id, message_id)
            if message.status != last_status:
                last_status, status_since = message.status, time.time()
            a = query_attachment(message)
            key = a and (a.attachment_id, a.query.statement_id)
            if a and key != fetched and message.status not in RUNNING_QUERY:
                try:
                    # Genie ran the query as the read-only service principal; this only reads its result
                    result = client.genie.get_message_attachment_query_result(
                        space, conversation_id, message_id, a.attachment_id)
                    record["df"] = to_df(result.statement_response).head(MAX_ROWS)
                    record["sql"], record["text"], fetched = a.query.query, a.query.description or "", key
                except Exception:
                    if message.status in FINISHED:
                        raise
                    # not finished yet, or failed and Genie is retrying: look again on the next check
            if message.status in FINISHED:
                break
            if time.time() - start > GENIE_TIMEOUT.total_seconds():
                raise TimeoutError(f"Genie took longer than {GENIE_TIMEOUT.seconds} seconds")
            if show:
                show(record, stage_text(message.status, record["df"] is not None, time.time() - status_since))
            time.sleep(POLL_SECONDS)
        if message.status != MessageStatus.COMPLETED:
            raise GenieFailed(message.error.error if message.error else message.status.value)
        texts = []
        for a in message.attachments or []:
            if a.text and a.text.content:
                texts.append(a.text.content)
            if a.suggested_questions and a.suggested_questions.questions:
                record["suggestions"] = a.suggested_questions.questions
            if a.query and a.query.query and a.query.description:
                texts.append(a.query.description)
        record["text"] = "\n\n".join(texts)
        if record["df"] is not None:
            status, row_count = "ok", len(record["df"])
        else:
            status, record["sql"] = "no_sql", None
    except Exception as e:
        record["error"] = "Something went wrong answering that question. Try rephrasing it."
        record["detail"] = str(e)[:300]
        # A connection or login failure (DatabricksError is an OSError), or a timeout, turns questions off
        # for a while; a question Genie couldn't answer does not
        record["outage"] = isinstance(e, (OSError, SetupError))
        record["df"] = record["sql"] = None
    finally:
        try:
            log_question(question, status, record["sql"], row_count, int((time.time() - start) * 1000))
        except Exception:
            pass  # a failed log write should not hide the answer
        st.session_state.asked += 1
    return record


def show_answer(r):
    """Genie's answer: text, rows (with a chart when they suit one) and the SQL."""
    if r["text"]:
        st.write(r["text"])
    if r["error"]:
        st.error(r["error"])
    if r["df"] is not None:
        if r["df"].empty:
            st.info("The query ran but returned no rows.")
        else:
            chart = auto_chart(r["df"])
            if chart is not None:
                st.altair_chart(chart, width="stretch")
            st.dataframe(r["df"], hide_index=True, width="stretch")
    if r["sql"]:
        with st.expander("SQL generated by Genie"):
            st.code(r["sql"], language="sql")


def show_record(r):
    # One bordered card per question: the question as the card's heading, Genie's answer below it
    with st.container(border=True):
        st.markdown(f"**{r['question']}**")
        show_answer(r)
        for s in r["suggestions"]:
            st.button(s, key=f"sugg-{uuid.uuid4()}", on_click=queue_question, args=(s,))


def live_card(question):
    """A card for the question being answered; returns the show(record, stage) callback that fills it in."""
    with st.container(border=True):
        st.markdown(f"**{question}**")
        stage_slot, body_slot = st.empty(), st.empty()
    start, drawn = time.time(), {"key": None}

    def show(record, stage):
        stage_slot.caption(f"{stage}... {time.time() - start:.0f} s")
        key = (record["sql"], record["text"])  # redraw the rows only when they change, not on every check
        if record["df"] is not None and key != drawn["key"]:
            drawn["key"] = key
            with body_slot.container():
                show_answer(record)
    show(dict(text="", sql=None, df=None, error=None), "Sending your question to Genie")
    return show


def queue_question(q):
    st.session_state.pending = q


# Theme comes from .streamlit/config.toml at the repo root (Daniel Livingston brand: navy, teal, one amber highlight)
st.set_page_config(page_title="Ask the Fleet", page_icon=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "assets", "favicon.png"), layout="wide")
for key, default in [("session_id", str(uuid.uuid4())), ("asked", 0), ("history", []), ("pending", None)]:
    st.session_state.setdefault(key, default)

st.title("Ask the Fleet")
# The brand's short amber rule under the headline
st.markdown('<div style="width:56px;height:4px;background:#f0a742;border-radius:2px;margin:-0.5rem 0 1rem"></div>',
            unsafe_allow_html=True)
st.markdown(
    "Ask questions about 709 NASA turbofan engines that were run until they failed. "
    "Your question goes to a **Databricks Genie** space, which writes SQL against governed "
    "**Unity Catalog metric views** of reliability metrics; the answer comes straight from Databricks. "
    f"[Source code]({REPO_URL}) · [Guided tour of how it works]({TOUR_URL})"
)

ask_tab, report_tab, model_tab, how_tab = st.tabs(["Ask a question", "Fleet report", "Modeling", "How it works"])

with ask_tab:
    # Nothing here calls Databricks: the secrets check is local, and the count and any connection
    # failure are the ones the last question saw
    state = shared_state()
    problem = secrets_problem()
    failed_recently = state["failed_at"] is not None and \
        time.time() - state["failed_at"] < RETRY_AFTER_FAILURE.total_seconds()
    connected = problem is None and not failed_recently
    if not connected:
        st.error("The demo can't reach Databricks right now, so questions are turned off. Please try again later.")
        with st.expander("Details for the app owner"):
            st.write(problem or state["error"])
    used_today = known_used_today()
    left_today = None if used_today is None else max(0, DAILY_LIMIT - used_today)
    left_session = max(0, SESSION_LIMIT - st.session_state.asked)
    can_ask = connected and left_session > 0 and left_today != 0

    if connected:
        shared = (f"Up to {DAILY_LIMIT} questions a day across all visitors" if left_today is None
                  else f"{left_today} of {DAILY_LIMIT} questions left today across all visitors")
        st.caption(f"{shared} · {left_session} of {SESSION_LIMIT} left for you. "
                   "Questions are logged to improve the demo.")
        if not can_ask:
            st.warning("The question limit has been reached. It resets at midnight UTC. "
                       "The Fleet report tab still works.")

    st.write("Try one:")
    cols = st.columns(3)
    for i, s in enumerate(SUGGESTIONS):
        cols[i % 3].button(s, key=f"suggest-{i}", on_click=queue_question, args=(s,),
                           disabled=not can_ask, width="stretch")

    for r in st.session_state.history:
        show_record(r)
    # The question being answered is drawn here, where its finished card will appear after the rerun
    # (the chat input sits inline in a tab, so anything drawn after it would show below it)
    live_slot = st.container()

    typed = st.chat_input("Ask about engine life, failures, sensors or health stages",
                          max_chars=MAX_QUESTION_CHARS, disabled=not can_ask)
    question = typed or st.session_state.pending
    st.session_state.pending = None
    if question and can_ask:
        question = question.strip()[:MAX_QUESTION_CHARS]
        with live_slot:
            show = live_card(question)
        record = ask(question, show)
        if record is not None:
            st.session_state.history.append(record)
        st.rerun()  # shows the answer, or the notice for a failed connection or a used-up daily limit

with report_tab:
    try:
        st.caption(f"Every number comes from the metric views {METRIC_VIEWS}, saved "
                   f"{load_snapshot()['exported_at'][:10]}. The NASA data is fixed, so the snapshot does not go stale.")
        render_report(fetch_snapshot, backend="databricks")
    except Exception as e:
        st.error("The report could not be loaded.")
        with st.expander("Details for the app owner"):
            st.write(f"{type(e).__name__}: {str(e)[:200]}")

with model_tab:
    render_modeling()

with how_tab:
    st.markdown(f"""
**Metrics are defined once, in Unity Catalog metric views.** `fleet_engines` (one row per engine) and
`fleet_cycles` (one row per engine per cycle) hold the reliability metrics, such as mean time to failure,
with comments and synonyms that help Genie map a question to the right definition. Keeping the two grains
apart means engine counts never fan out to cycle rows.

**They are checked on every pipeline run.** The Databricks Job that builds them recomputes each key metric
with plain SQL on the tables and fails if any value differs.

**This app is locked down.** It signs in as a Databricks service principal that can only read the metric
views and write to the question log. Genie runs its SQL under that identity, so a question can't change
data. Questions are capped at {DAILY_LIMIT} a day.

The same pipeline was first built on Snowflake (semantic view and Cortex Analyst); both versions are in
the repo. [Source code and full write-up]({REPO_URL})
""")
