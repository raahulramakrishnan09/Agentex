"""Streamlit UI: chat, tasks, reminders, confirmations, model status."""
from __future__ import annotations

import threading

import streamlit as st

from agent.agent import AgentError, AgentEvent, Assistant
from config import settings
from database.db import DatabaseError, create_db_engine, init_db
from database.store_utils import StoreError
from llm.ollama_client import OllamaUnavailableError, check_connection
from memory.conversation_memory import ConversationMemory
from tools.services import Services, build_services
from utils.date_parser import DateParseError, ensure_future, format_iso, parse_day_filter, parse_when

st.set_page_config(page_title="Personal AI Assistant", page_icon="🤖", layout="wide")

VIEWS = ["💬 Chat", "✅ Tasks", "⏰ Reminders"]


@st.cache_resource
def get_services() -> tuple[ConversationMemory, Assistant, Services]:
    """Create the database, memory, task/reminder services and assistant once per server process."""
    engine = create_db_engine(settings.db_path)
    init_db(engine)
    memory = ConversationMemory(engine)
    services = build_services(engine)
    assistant = Assistant(memory, registry=services.registry)
    if settings.agent_warmup:  # load the model in the background so the first question is faster
        threading.Thread(target=assistant.warm_up, name="agentex-warmup", daemon=True).start()
    return memory, assistant, services


def ensure_conversation(memory: ConversationMemory) -> int:
    """Return a valid current conversation id (session state only stores this pointer)."""
    conversations = memory.list_conversations()
    current = st.session_state.get("conversation_id")
    if current not in {c.id for c in conversations}:
        current = conversations[0].id if conversations else memory.create_conversation()
        st.session_state["conversation_id"] = current
        st.session_state.pop("pending_action", None)
    return current


def render_connection_status() -> None:
    if "conn_status" not in st.session_state:
        st.session_state["conn_status"] = check_connection()
    status = st.session_state["conn_status"]
    if status.ok:
        st.success(status.message)
    elif status.server_up:
        st.warning(status.message)
    else:
        st.error(status.message)
    if st.button("Re-check connection"):
        st.session_state["conn_status"] = check_connection()
        st.rerun()


def render_destructive_controls(memory: ConversationMemory, current_id: int) -> None:
    """Clear/Delete with an explicit confirmation step."""
    pending = st.session_state.get("pending_action")
    if pending and pending[1] == current_id:
        action = pending[0]
        st.warning(f"Really {action} this conversation? This cannot be undone.")
        confirm, cancel = st.columns(2)
        if confirm.button("Confirm", type="primary"):
            if action == "clear":
                memory.clear_conversation(current_id)
            else:
                memory.delete_conversation(current_id)
                st.session_state.pop("conversation_id", None)
            st.session_state.pop("pending_action", None)
            st.rerun()
        if cancel.button("Cancel"):
            st.session_state.pop("pending_action", None)
            st.rerun()
        return

    col_clear, col_delete = st.columns(2)
    if col_clear.button("Clear", help="Delete messages, keep the conversation"):
        st.session_state["pending_action"] = ("clear", current_id)
        st.rerun()
    if col_delete.button("Delete", help="Delete this conversation"):
        st.session_state["pending_action"] = ("delete", current_id)
        st.rerun()


def render_sidebar(memory: ConversationMemory, current_id: int) -> None:
    with st.sidebar:
        st.header("🤖 Assistant")
        st.radio("View", VIEWS, key="view", label_visibility="collapsed")
        render_connection_status()

        last = st.session_state.get("last_metrics")
        if last:
            st.caption(f"⏱ Last reply: {last}")
        if st.session_state.get("hidden_reasoning"):
            st.warning(
                "This model is still reasoning invisibly although thinking is off. That is what makes replies "
                "slow. See README: 'Slow replies' (use a non-thinking model build)."
            )

        st.divider()
        if st.button("➕ New conversation", type="primary"):
            st.session_state["conversation_id"] = memory.create_conversation()
            st.session_state.pop("pending_action", None)
            st.rerun()
        render_destructive_controls(memory, current_id)

        st.subheader("Conversations")
        for conv in memory.list_conversations():
            label = ("▶ " if conv.id == current_id else "") + conv.title
            if st.button(label, key=f"conv_{conv.id}"):
                st.session_state["conversation_id"] = conv.id
                st.session_state.pop("pending_action", None)
                st.rerun()


def format_event(event: AgentEvent) -> str:
    """One short, user-facing line per tool step (never reasoning or prompts)."""
    if event.kind == "tool_call":
        return f"🔧 Using **{event.name}**: `{event.detail}`"
    if event.kind == "confirmation":
        return "🛑 Waiting for your confirmation: nothing is deleted until you click Confirm below the chat."
    if event.kind == "tool_error":
        return f"⚠️ **{event.name}** could not complete: {event.detail}"
    return f"✅ **{event.name}** finished: `{event.detail}`"


def remember_metrics(metrics) -> None:
    st.session_state["last_metrics"] = metrics.summary()
    st.session_state["hidden_reasoning"] = metrics.hidden_reasoning_chars > 0


def stream_reply(assistant: Assistant, conversation_id: int, prompt: str, tool_box):
    """Yield reply chunks, showing tool steps in ``tool_box`` and a hint until the reply is ready."""
    indicator = st.empty()
    indicator.caption("⏳ Working on it… the reply appears when it is ready (CPU inference can take a while)")
    try:
        for piece in assistant.respond_stream(
            conversation_id,
            prompt,
            on_event=lambda event: tool_box.caption(format_event(event)),
            on_metrics=remember_metrics,
        ):
            indicator.empty()
            yield piece
    finally:
        indicator.empty()


def render_due_reminders(services: Services) -> None:
    """Reminders whose time has passed, including ones missed while the app was closed."""
    due = services.reminders.due()
    if not due:
        return
    st.warning(f"⏰ {len(due)} reminder(s) due or overdue. Reminders are checked whenever this page loads or you interact with it.")
    for reminder in due:
        text_col, button_col = st.columns([5, 1])
        text_col.markdown(f"**{format_iso(reminder.remind_at)}** — {reminder.message}")
        if button_col.button("Done", key=f"banner_done_{reminder.id}"):
            services.reminders.complete(reminder.id)
            st.rerun()


def render_pending_confirmations(memory: ConversationMemory, services: Services, conversation_id: int) -> None:
    """Confirm/Cancel buttons for deletions the assistant asked for. Only a click here deletes anything."""
    for action in services.pending.list_pending(conversation_id):
        st.warning(f"🛑 Waiting for your confirmation: {action.description}")
        confirm_col, cancel_col, _ = st.columns([1, 1, 5])
        decision = None
        if confirm_col.button("Confirm", key=f"confirm_{action.id}", type="primary"):
            decision = True
        if cancel_col.button("Cancel", key=f"cancel_{action.id}"):
            decision = False
        if decision is not None:
            message = services.pending.resolve(action.id, decision)
            memory.add_message(conversation_id, "assistant", message)  # keep the outcome in the conversation
            st.rerun()


def render_tasks_view(services: Services) -> None:
    st.subheader("✅ Tasks")
    with st.form("add_task", clear_on_submit=True):
        title = st.text_input("New task")
        due = st.text_input("Due (optional)", placeholder="tomorrow, next monday, 2026-12-05 17:00")
        if st.form_submit_button("Add task"):
            try:
                due_iso = parse_when(due).iso() if due.strip() else None
                task = services.tasks.add(title, due=due_iso)
                st.toast(f"Added task #{task.id}")
                st.rerun()
            except (StoreError, DateParseError) as exc:
                st.error(str(exc))

    status_col, due_col = st.columns(2)
    status = status_col.selectbox("Show", ["pending", "completed", "all"])
    due_choice = due_col.selectbox("Due", ["any", "today", "tomorrow", "this week", "overdue"])
    tasks = services.tasks.list(status, None if due_choice == "any" else parse_day_filter(due_choice))
    if not tasks:
        st.info("No tasks match.")
        return
    for task in tasks:
        done_col, title_col, due_col, delete_col = st.columns([1, 8, 3, 1])
        if task.status == "pending" and done_col.button("✔", key=f"task_done_{task.id}", help="Mark as done"):
            services.tasks.complete(task.id)
            st.rerun()
        title_col.markdown(f"~~{task.title}~~" if task.status == "completed" else f"**{task.title}**" + (f"  \n{task.description}" if task.description else ""))
        if task.due:
            due_col.caption(("🔴 " if task.is_overdue() else "") + format_iso(task.due))
        if delete_col.button("🗑", key=f"task_delete_{task.id}", help="Delete"):
            st.session_state["confirm_delete_task"] = task.id
            st.rerun()
        if st.session_state.get("confirm_delete_task") == task.id:
            st.warning(f"Delete task #{task.id} '{task.title}'? This cannot be undone.")
            yes_col, no_col, _ = st.columns([1, 1, 6])
            if yes_col.button("Yes, delete", key=f"task_yes_{task.id}", type="primary"):
                services.tasks.delete(task.id)
                st.session_state.pop("confirm_delete_task", None)
                st.rerun()
            if no_col.button("Cancel", key=f"task_no_{task.id}"):
                st.session_state.pop("confirm_delete_task", None)
                st.rerun()


def render_reminders_view(services: Services) -> None:
    st.subheader("⏰ Reminders")
    st.caption("Reminders are stored, not scheduled: nothing pops up while the app is closed. Missed ones appear in the banner at the top when you open the app.")
    with st.form("add_reminder", clear_on_submit=True):
        message = st.text_input("Remind me to")
        when = st.text_input("When", placeholder="tomorrow at 5pm, in 2 hours, 2026-12-05 14:30")
        if st.form_submit_button("Add reminder"):
            try:
                parsed = parse_when(when, require_time=True)
                ensure_future(parsed.to_datetime())
                reminder = services.reminders.add(message, parsed.iso())
                st.toast(f"Reminder #{reminder.id} set for {format_iso(reminder.remind_at)}")
                st.rerun()
            except (StoreError, DateParseError) as exc:
                st.error(str(exc))

    upcoming = services.reminders.upcoming()
    if not upcoming:
        st.info("No upcoming reminders.")
    for reminder in upcoming:
        text_col, done_col, delete_col = st.columns([8, 1, 1])
        text_col.markdown(f"**{format_iso(reminder.remind_at)}** — {reminder.message}")
        if done_col.button("✔", key=f"rem_done_{reminder.id}", help="Mark as done"):
            services.reminders.complete(reminder.id)
            st.rerun()
        if delete_col.button("🗑", key=f"rem_delete_{reminder.id}", help="Delete"):
            st.session_state["confirm_delete_reminder"] = reminder.id
            st.rerun()
        if st.session_state.get("confirm_delete_reminder") == reminder.id:
            st.warning(f"Delete reminder #{reminder.id} '{reminder.message}'? This cannot be undone.")
            yes_col, no_col, _ = st.columns([1, 1, 6])
            if yes_col.button("Yes, delete", key=f"rem_yes_{reminder.id}", type="primary"):
                services.reminders.delete(reminder.id)
                st.session_state.pop("confirm_delete_reminder", None)
                st.rerun()
            if no_col.button("Cancel", key=f"rem_no_{reminder.id}"):
                st.session_state.pop("confirm_delete_reminder", None)
                st.rerun()
    completed = services.reminders.list("completed")
    if completed:
        with st.expander(f"Completed ({len(completed)})"):
            for reminder in completed:
                st.caption(f"{format_iso(reminder.remind_at)} — {reminder.message}")


def render_chat(memory: ConversationMemory, assistant: Assistant, services: Services, current_id: int) -> None:
    for msg in memory.get_messages(current_id):
        with st.chat_message(msg.role):
            st.markdown(msg.content)
    render_pending_confirmations(memory, services, current_id)

    prompt = st.chat_input("Message your assistant…")
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            tool_box = st.container()  # tool steps appear here; not saved to history
            st.write_stream(stream_reply(assistant, current_id, prompt, tool_box))
        except ValueError as exc:
            st.warning(str(exc))
            return
        except AgentError as exc:
            st.error(f"{exc}\n\nYour message was not saved. Try again, or set AGENT_ENABLED=false for plain chat.")
            return
        except OllamaUnavailableError as exc:
            st.session_state["conn_status"] = check_connection()
            st.error(f"{exc}\n\nYour message was not saved; fix the issue and send it again.")
            return
    st.rerun()  # reload from SQLite so the sidebar title and any confirmation buttons appear


def main() -> None:
    st.title("Personal AI Assistant")
    try:
        memory, assistant, services = get_services()
        current_id = ensure_conversation(memory)
        render_sidebar(memory, current_id)
        render_due_reminders(services)
        view = st.session_state.get("view", VIEWS[0])
        if view == VIEWS[1]:
            render_tasks_view(services)
        elif view == VIEWS[2]:
            render_reminders_view(services)
        else:
            render_chat(memory, assistant, services, current_id)
    except DatabaseError as exc:
        st.error(f"Database error: {exc}")


main()
