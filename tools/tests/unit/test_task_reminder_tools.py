

def test_tool_text_gives_the_model_no_reason_to_ask_before_acting(svc):
    # Probe finding: "must confirm in the app" made the model ask the user first instead of calling delete_*.
    descriptions = {s["function"]["name"]: s["function"]["description"] for s in svc.registry.openai_schemas()}
    assert "confirm" not in descriptions["delete_task"].lower() and "confirm" not in descriptions["delete_reminder"].lower()
    hints = " ".join(svc.registry.usage_hints())
    assert "confirm in the app" not in hints
    assert "never state or guess" in hints and "do not ask for more details first" in hints
    assert hints.count("call list_tasks") == 1 and hints.count("call list_reminders") == 1