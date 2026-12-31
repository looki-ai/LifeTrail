import asyncio
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml
from harbor.agents.factory import AgentFactory
from harbor.models.job.config import JobConfig
from openai.types.chat import ChatCompletionChunk

from lifetrail import agents, banks, embeddings
from lifetrail.adapter import TEMPLATE, LifeTrailAdapter

sys.path.insert(0, str(TEMPLATE / "environment"))
import memory_server


def row(name, kind, day, hour, text, photos=(), **values):
    start, end = f"2026-08-{day:02}T{hour:02}:00:00+08:00", f"2026-08-{day:02}T{hour:02}:30:00+08:00"
    photos = [{"id": photo, "time": start, "description": description} for photo, description in photos]
    return {"id": name, "kind": kind, "start_time": start, "end_time": end, "title": name, "text": text, "tags": [], "photos": photos, **values}


@pytest.fixture
def source(tmp_path):
    records = [
        row("r0", "moment", 1, 8, "Coffee with person_A.", [("p0", "A blue mug on a table.")], location="city_A"),
        row("r1", "moment", 1, 9, "Reading a map.", [("p1", "A paper map with a red circle.")]),
        row("r2", "weekly", 1, 10, "The user asked about trains."),
        row("r3", "moment", 1, 11, "A phone call.", audio="A talk about train tickets."),
        row("r4", "daily", 1, 23, "The user had coffee and planned a trip."),
        row("r5", "moment", 2, 8, "Coffee again, alone.", [("p5", "An empty platform.")]),
        row("r6", "moment", 2, 13, "Later on the same day."),
        row("r7", "moment", 3, 9, "In the future."),
    ]
    question = {"id": "u1-q0", "user": "u1", "task": "image_localization", "modality": "image", "anchor_time": "2026-08-02T12:00:00+08:00",
                "question": "When was this {photo} taken?", "options": [{"key": "A", "text": "one"}, {"key": "B", "text": "two"}], "answer": "B", "query_photo": "p1",
                "evidence_ids": ["r1", "r5"]}
    (tmp_path / "records").mkdir()
    (tmp_path / "records/u1.jsonl").write_text("".join(json.dumps(value) + "\n" for value in records))
    (tmp_path / "questions.json").write_text(json.dumps([question]))
    (tmp_path / "questions_extra.json").write_text(json.dumps([{**question, "id": "u1-q1", "anchor_time": "2026-08-03T12:00:00+08:00"}]))
    return tmp_path


@pytest.fixture
def task(source):
    assert LifeTrailAdapter(source, source / "tasks").run() == ["u1-q0"]
    return source / "tasks/u1-q0"


@pytest.fixture
def memory(task):
    return memory_server.Memory(task / "environment")


def test_task_holds_only_the_visible_history_and_hides_the_answer(task):
    rows = [json.loads(line) for line in (task / "environment/records.jsonl").open()]
    assert [value["title"] for value in rows] == ["r0", "r2", "r3", "r4", "r5"]
    assert [value["id"] for value in rows] == ["r0", "r1", "r2", "r3", "r4"] and [photo["id"] for value in rows for photo in value["photos"]] == ["p0", "p1"]
    assert sorted(path.name for path in (task / "environment").iterdir()) == ["Dockerfile", "current_time", "memory_server.py", "records.jsonl", "tools.yaml"]
    instruction = (task / "instruction.md").read_text()
    assert "Description of the query photograph: A paper map with a red circle.\nWhen was this {photo} taken?\nA. one\nB. two\n</question>" in instruction
    assert json.loads((task / "tests/gold.json").read_text()) == {"answer": "B", "keys": ["A", "B"]}
    assert json.loads((task / "solution/evidence.json").read_text()) == ["r4"]
    assert "echo B > /app/answer.txt" in (task / "solution/solve.sh").read_text()
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["task"]["name"] == "lifetrail/u1-q0" and config["metadata"]["difficulty"] == "hard" and config["metadata"]["visible_records"] == 5


def test_the_baselines_config_uses_the_names_of_the_agents():
    config = JobConfig.model_validate(yaml.safe_load((Path(__file__).parents[1] / "run_lifetrail_baselines.yaml").read_text()))
    assert [agent.name for agent in config.agents] == [AgentFactory.get_agent_class_from_config(agent).name() for agent in config.agents]
    assert [agent.name for agent in config.agents] == ["no-evidence", "summaries", "gold-evidence", "naive-rag", "amem", "mem0", "memfit", "agentic-rag"]


def test_selection_and_overwrite(source, task):
    (task / "instruction.md").write_text("changed")
    LifeTrailAdapter(source, source / "tasks").run()
    assert (task / "instruction.md").read_text() == "changed"
    LifeTrailAdapter(source, source / "tasks", overwrite=True, task_ids=["u1-q0"]).run()
    assert "<question>" in (task / "instruction.md").read_text()
    with pytest.raises(ValueError, match="u9-q9"):
        LifeTrailAdapter(source, source / "tasks", task_ids=["u9-q9"]).run()


def test_extra_questions_are_used_only_on_request(source):
    assert LifeTrailAdapter(source, source / "tasks").run() == ["u1-q0"]
    assert LifeTrailAdapter(source, source / "tasks", extra=True).run() == ["u1-q0", "u1-q1"]
    assert tomllib.loads((source / "tasks/u1-q1/task.toml").read_text())["metadata"]["difficulty"] == "medium"
    assert [len(banks.moments(source, "u1", extra)) for extra in (False, True)] == [4, 6]
    assert [any("In the future." in text for text in embeddings.pending(source, extra=extra)) for extra in (False, True)] == [False, True]


def test_an_interrupted_generation_leaves_no_finished_task(source, monkeypatch):
    monkeypatch.setattr("lifetrail.adapter.fill", lambda *_: (_ for _ in ()).throw(OSError("No space left on device")))
    with pytest.raises(OSError):
        LifeTrailAdapter(source, source / "tasks").run()
    assert not (source / "tasks/u1-q0").exists()
    monkeypatch.undo()
    LifeTrailAdapter(source, source / "tasks").run()
    assert [path.name for path in (source / "tasks").iterdir()] == ["u1-q0"]


def test_moment_search_uses_keywords_and_time_windows(memory):
    def search(**query):
        text, failed = memory.call("moment_search", {"user_query": "q", "sub_queries": [{"sub_query": "q", **query}]})
        assert not failed
        return text if text == memory_server.MESSAGES["no_moments"] else list(json.loads(text))
    assert search(keywords="coffee") == ["0", "4"]
    assert search(keywords="coffee", start_date="2026-08-02") == ["4"]
    assert search(keywords="phone") == ["2"] and search(keywords="city_A") == ["0"]
    assert search(keywords="") == ["0", "2", "4"] and search(keywords="", end_date="2026-08-01 10:00") == ["0"]
    assert search(keywords="the") == search(keywords="submarine, mug") == memory_server.MESSAGES["no_moments"]


def test_recaps_and_photo_descriptions(memory):
    recaps, _ = memory.call("event_recap_search", {"event_types": ["DAILY"], "start_date": "2026-08-01 00:00", "end_date": "2026-08-01 23:59"})
    assert [value["type"] for value in json.loads(recaps)] == ["DAILY"]
    text, failed = memory.call("memory_file_reader", {"purpose": "mug", "selected_indices": [0.0, 2]})
    assert not failed and "A blue mug on a table." in text and "Source 2, audio summary: A talk about train tickets." in text


def test_long_selections_keep_the_most_relevant_photos_in_order(memory):
    memory.records[0]["photos"] = [{"id": f"p{at}", "time": "2026-08-01T08:00:00+08:00", "description": f"Wall number {at}." + " A red kite." * (at in (3, 17))} for at in range(20)]
    text, _ = memory.call("memory_file_reader", {"purpose": "red kite", "selected_indices": [0]})
    kept = [line for line in text.splitlines() if line.startswith("Wall")]
    assert len(kept) == 10 and [line for line in kept if "kite" in line] == ["Wall number 3. A red kite.", "Wall number 17. A red kite."]


@pytest.mark.parametrize("name, arguments, message", [
    ("moment_search", {"user_query": "q"}, "sub_queries"),
    ("moment_search", {"user_query": "q", "sub_queries": [{"sub_query": "q", "start_date": "yesterday"}]}, "YYYY-MM-DD"),
    ("moment_search", {"user_query": "q", "sub_queries": [{"sub_query": "q", "start_date": "2026-08-02", "end_date": "2026-08-01"}]}, "start_date"),
    ("memory_file_reader", {"purpose": "p", "selected_indices": [99]}, "No valid sources"),
    ("drop_table", {}, "no such tool"),
])
def test_wrong_calls_return_an_error_text(memory, name, arguments, message):
    text, failed = memory.call(name, arguments)
    assert failed and message in text


@pytest.mark.parametrize("written, reward, answered", [("B\n", 1, 1), ("B.", 1, 1), ("A", 0, 1), ("C", 0, 0), ("The answer is B", 0, 0), (None, 0, 0)])
def test_scoring(task, tmp_path, written, reward, answered):
    script = (task / "tests/score.py").read_text()
    for name in ("/tests/gold.json", "/app/answer.txt", "/logs/verifier/reward.json"):
        script = script.replace(name, str(tmp_path / Path(name).name))
    (tmp_path / "gold.json").write_text((task / "tests/gold.json").read_text())
    if written is not None:
        (tmp_path / "answer.txt").write_text(written)
    subprocess.run([sys.executable, "-c", script], check=True)
    assert json.loads((tmp_path / "reward.json").read_text()) == {"reward": reward, "answered": answered}


def test_reader_retrieval_and_answer_parsing(task):
    rows = [json.loads(line) for line in (task / "environment/records.jsonl").open()]
    assert [value["id"] for value in agents.retrieve("Who drank from the blue mug?", rows, 2)][0] == "r0"
    assert "Image: A blue mug on a table." in agents.record_text(rows[0])
    assert [agents.parse_choice(text) for text in ("A", " B.\n", '{"choice": "C"}', '"D"', "UNKNOWN", "7")] == ["A", "B", "C", "D", None, None]


def test_saved_vectors_are_searched_without_new_requests(task, tmp_path):
    rows = [json.loads(line) for line in (task / "environment/records.jsonl").open()]
    store = embeddings.Embeddings(tmp_path / "vectors.sqlite", "http://127.0.0.1:9", "unused")
    for at, text in enumerate(["query", *map(embeddings.record_text, rows)]):
        vector = np.eye(8, dtype=np.float32)[0 if at in (0, 3) else at]
        store.store.execute("INSERT INTO vectors VALUES (?, ?)", (store.key(text), vector.tobytes()))
    assert [value["id"] for value in asyncio.run(store.search("query", rows, 1))] == [rows[2]["id"]]


def test_hybrid_search_joins_embeddings_and_keywords(memory, tmp_path):
    texts = [memory.moment_text(memory.records[at]) for at in memory.moments.positions]
    store = embeddings.Embeddings(tmp_path / "vectors.sqlite", "http://127.0.0.1:9", "unused")
    for at, text in enumerate(["coffee", *texts]):
        vector = np.eye(8, dtype=np.float32)[0 if text.startswith(("coffee", "r3")) else at]
        store.store.execute("INSERT INTO vectors VALUES (?, ?)", (store.key(text), vector.tobytes()))
    names = lambda found: [memory.records[at]["id"] for at in found]
    plain, index = memory.moments, agents.HybridIndex(memory.moments, texts, store)
    everything = set(plain.positions)
    assert set(names(plain.search("coffee", everything, 3))) == {"r0", "r4"}
    assert names(index.search("coffee", everything, 3))[2] == "r2"
    assert names(index.search("coffee", {at for at in everything if memory.records[at]["id"] == "r2"}, 3)) == ["r2"]


def test_a_bank_returns_only_memories_whose_sources_are_visible(tmp_path):
    texts = ["red kite", "blue mug", "red kite again"]
    keys = [banks.source_key(text) for text in texts]
    notes = [{"source": key, "sources": sources, "time": f"2026-08-0{at + 1}T08:00:00+08:00", "links": links, "annotation": ""} for at, (key, sources, links) in enumerate(zip(keys, [keys[:1], keys[1:2], [keys[0], keys[2]]], [[], [0], []]))]
    (tmp_path / "u1.json").write_text(json.dumps({"notes": notes}))
    store = embeddings.Embeddings(tmp_path / "vectors.sqlite", "http://127.0.0.1:9", "unused")
    for at, text in enumerate(["kite", *(f"content:{text} " for text in texts)]):
        store.store.execute("INSERT INTO vectors VALUES (?, ?)", (store.key(text), np.eye(8, dtype=np.float32)[(0, 0, 1, 0)[at]].tobytes()))
    store.store.commit()
    recall = lambda visible, limit: [memory["text"][27:] for memory in banks.recall("amem", tmp_path / "u1.json", tmp_path / "vectors.sqlite", "http://127.0.0.1:9", "unused", "kite", {keys[at]: texts[at] for at in visible}, limit)]
    assert sorted(recall((0, 1, 2), 2)) == ["red kite", "red kite again"]
    assert recall((0, 1), 1) == ["red kite"] and recall((1, 2), 3) == ["blue mug"]


def test_photos_of_a_memory_are_added_only_when_its_text_does_not_hold_them():
    source = row("r0", "moment", 1, 8, "Coffee.", [("p0", "A blue mug."), ("p1", "A red kite.")])
    content = agents.memory_messages("Which color?", [{"text": "Image: A blue mug.", "sources": [source]}, {"text": "Coffee in the morning.", "sources": [source]}])[0]["content"]
    assert content.count("A blue mug.") == 1 and content.count("A red kite.") == 1
    assert "Retrieved photograph from memory #1 (source r0" in content


def test_a_streamed_reply_is_joined_with_its_reasoning_and_parallel_calls():
    call = lambda index, **values: {"tool_calls": [{"index": index, **values}]}
    thought = lambda **values: {"reasoning_details": [{"type": "reasoning.text", "index": 0, "format": "unknown", **values}]}
    deltas = [{"role": "assistant", "content": ""}, {"reasoning_content": "Look "}, {"reasoning_content": "it up."}, thought(text="Look ", signature=None), thought(text="it up.", signature="s1"),
              call(0, id="c0", type="function", function={"name": "moment_search", "arguments": ""}), call(0, function={"arguments": '{"a": '}), call(0, function={"arguments": "1}"}),
              call(1, id="c1", type="function", function={"name": "memory_file_reader", "arguments": "{}"})]
    base = {"id": "x", "created": 0, "model": "m", "object": "chat.completion.chunk"}
    chunks = [{**base, "choices": [{"index": 0, "delta": delta}]} for delta in deltas]
    chunks += [{**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}, {**base, "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}}]

    async def stream():
        for chunk in chunks:
            yield ChatCompletionChunk.model_validate(chunk)

    message, finish, usage = asyncio.run(agents.collect(stream()))
    assert finish == "tool_calls" and usage == {"prompt_tokens": 5, "completion_tokens": 7, "cached_tokens": 0}
    assert message == {"role": "assistant", "content": "", "reasoning_content": "Look it up.",
                       "reasoning_details": [{"type": "reasoning.text", "index": 0, "format": "unknown", "text": "Look it up.", "signature": "s1"}],
                       "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "moment_search", "arguments": '{"a": 1}'}}, {"id": "c1", "type": "function", "function": {"name": "memory_file_reader", "arguments": "{}"}}]}
