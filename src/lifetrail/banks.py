import argparse
import asyncio
import hashlib
import json
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from openai import BadRequestError, OpenAI

from lifetrail.adapter import load_questions
from lifetrail.embeddings import DIMENSIONS, Embeddings, record_text

PROMPTS = yaml.safe_load(Path(__file__).with_name("prompts.yaml").read_text())["amem"]
NEIGHBORS, ALPHA, HISTORY, OWNER = 5, 0.5, 10, "user"
JSON = {"type": "json_object"}
MOMENT = threading.local()


def source_key(text):
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def parsed(text):
    start, end = text.find("{"), text.rfind("}")
    try:
        value = json.loads(text[start : end + 1]) if 0 <= start < end else {}
    except ValueError:
        value = {}
    return value if isinstance(value, dict) else {}


class Vectors:
    def __init__(self, embeddings):
        self.embeddings, self.runner = embeddings, asyncio.Runner()

    async def together(self, texts):
        return await asyncio.gather(*map(self.embeddings.embed, texts))

    def __call__(self, texts):
        return self.runner.run(self.together(texts))


class Writer:
    def __init__(self, store, client, model, request):
        self.client, self.model, self.request, self.lock = client, model, request, threading.Lock()
        self.store = sqlite3.connect(store, timeout=120, check_same_thread=False)
        self.store.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, text TEXT NOT NULL)")

    def __call__(self, messages, max_tokens=4096, response_format=None):
        shape = {"response_format": response_format} if response_format else {}
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, **shape, **self.request}
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        with self.lock:
            row = self.store.execute("SELECT text FROM replies WHERE key = ?", (key,)).fetchone()
        if row:
            return row[0]
        extra = {name: body.pop(name) for name in self.request}
        text = self.client.chat.completions.create(**body, extra_body=extra).choices[0].message.content or ""
        with self.lock, self.store:
            self.store.execute("INSERT OR REPLACE INTO replies VALUES (?, ?)", (key, text))
        return text


class AMem:
    def __init__(self, vectors, state=None, texts=None):
        self.vectors, self.notes, self.matrix = vectors, [], []
        texts = texts or {}
        for note in (state or {}).get("notes", []):
            self.notes.append({**note, "text": texts.get(note["source"])})
        shown = [note for note in self.notes if note["text"] is not None]
        for note, vector in zip(shown, vectors([self.document(note) for note in shown]) if shown else []):
            note["vector"] = vector

    @staticmethod
    def document(note):
        return f"content:{note['text']} {note['annotation']}"

    def search(self, query, limit, allowed=None):
        from rank_bm25 import BM25Okapi

        places = [at for at, note in enumerate(self.notes) if allowed is None or allowed.issuperset(note["sources"])]
        if not places:
            return []
        words = BM25Okapi([self.document(self.notes[at]).lower().split() for at in places]).get_scores(query.lower().split())
        spread = words.max() - words.min()
        words = (words - words.min()) / (spread + 1e-6) if spread > 0 else np.zeros_like(words)
        meaning = np.stack([self.notes[at]["vector"] for at in places]) @ self.vectors([query])[0]
        return [places[at] for at in np.argsort(ALPHA * words + (1 - ALPHA) * meaning)[-limit:][::-1]]

    def add(self, text, row, source, write):
        near = self.search(text, NEIGHBORS)
        found = parsed(write([{"role": "user", "content": PROMPTS["note"].format(content=text)}], response_format=JSON))
        note = {"source": source, "sources": [source], "time": row["end_time"], "text": text, "links": [], "keywords": found.get("keywords") or [], "context": found.get("context") or "General", "tags": found.get("tags") or []}
        neighbors = "\n".join(f"memory index:{at}\t talk start time:{self.notes[at]['time']}\t memory content: {self.notes[at]['text']}\t memory context: {self.notes[at]['context']}\t "
                              f"memory keywords: {self.notes[at]['keywords']}\t memory tags: {self.notes[at]['tags']}" for at in near)
        plan = parsed(write([{"role": "user", "content": PROMPTS["evolution"].format(context=note["context"], content=text, keywords=", ".join(map(str, note["keywords"])), nearest_neighbors_memories=neighbors, neighbor_number=len(near))}], response_format=JSON))
        actions = plan.get("actions") or [] if plan.get("should_evolve") else []
        if "strengthen" in actions:
            note["links"] = [at for at in plan.get("suggested_connections") or [] if isinstance(at, int) and 0 <= at < len(self.notes)]
            changed = plan.get("tags_to_update") or note["tags"]
            if note["links"] or changed != note["tags"]:
                note["sources"] = sorted({source, *(name for at in near for name in self.notes[at]["sources"])})
            note["tags"] = changed
        if "update_neighbor" in actions:
            for field, values in (("context", plan.get("new_context_neighborhood") or []), ("tags", plan.get("new_tags_neighborhood") or [])):
                for at, value in zip(near, values):
                    self.notes[at][field] = value
        note["annotation"] = f"context:{note['context']} keywords:{', '.join(map(str, note['keywords']))} tags:{', '.join(map(str, note['tags']))}"
        note["vector"] = self.vectors([self.document(note)])[0]
        self.notes.append(note)

    def state(self):
        return {"notes": [{key: note[key] for key in ("source", "sources", "time", "links", "annotation")} for note in self.notes]}

    def recall(self, query, limit, allowed):
        places = self.search(query, limit, allowed)
        linked = sorted({link for at in places for link in self.notes[at]["links"] if link not in places and allowed.issuperset(self.notes[link]["sources"])})
        return [{"text": f"{self.notes[at]['time']}: {self.notes[at]['text']}", "sources": self.notes[at]["sources"]} for at in [*places, *linked]]


def dated_extraction():
    import mem0.memory.main as native

    original = native.generate_additive_extraction_prompt
    if not hasattr(original, "dated"):
        def prompt(*args, **kwargs):
            return original(*args, **{**kwargs, "timestamp": MOMENT.time, "current_date": MOMENT.time[:10]})

        prompt.dated = True
        native.generate_additive_extraction_prompt = prompt


class Mem0:
    def __init__(self, vectors, state=None, texts=None):
        os.environ["MEM0_TELEMETRY"] = "false"
        from mem0 import Memory
        from qdrant_client import QdrantClient

        dated_extraction()
        unused = {"model": "unused", "api_key": "unused"}
        store = {"collection_name": "lifetrail", "embedding_model_dims": DIMENSIONS, "client": QdrantClient(":memory:")}
        self.engine = Memory.from_config({"llm": {"provider": "openai", "config": unused}, "embedder": {"provider": "openai", "config": unused},
                                          "vector_store": {"provider": "qdrant", "config": store}, "history_db_path": ":memory:"})
        many = lambda texts, *_, **__: [vector.tolist() for vector in vectors(texts)]
        self.engine.embedding_model = SimpleNamespace(embed=lambda text, *_, **__: many([text])[0], embed_batch=many)
        self.sources, self.seen = {}, []
        if state:
            allowed = set(texts)
            self.sources = {name: found for name, found in state["sources"].items() if allowed.issuperset(found)}
            entities = [{**row, "payload": {**row["payload"], "linked_memory_ids": [name for name in row["payload"]["linked_memory_ids"] if name in self.sources]}} for row in state["entities"]]
            for target, rows in ((self.engine.vector_store, [row for row in state["memories"] if row["id"] in self.sources]), (self.engine.entity_store, [row for row in entities if row["payload"]["linked_memory_ids"]])):
                if rows:
                    target.insert(vectors=many([row["payload"]["data"] for row in rows]), ids=[row["id"] for row in rows], payloads=[row["payload"] for row in rows])

    def add(self, text, row, source, write):
        used, search, MOMENT.time = {source, *self.seen[-HISTORY:]}, self.engine.vector_store.search, row["end_time"]

        def watched(*args, **kwargs):
            found = search(*args, **kwargs)
            used.update(name for value in found for name in self.sources.get(str(value.id), []))
            return found

        self.engine.llm = SimpleNamespace(generate_response=lambda messages, **_: self.shaped(write(messages, response_format=JSON)))
        self.engine.vector_store.search = watched
        try:
            added = self.engine.add(text, user_id=OWNER, metadata={"source": source})["results"]
        finally:
            self.engine.vector_store.search = search
        self.sources.update({str(value["id"]): sorted(used) for value in added})
        self.seen.append(source)

    @staticmethod
    def shaped(text):
        body = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return f'{{"memory": {body}}}' if body.startswith("[") else text

    def state(self):
        rows = lambda store: [{"id": str(row.id), "payload": row.payload} for row in store.list(top_k=1000000)[0]]
        return {"memories": rows(self.engine.vector_store), "entities": rows(self.engine.entity_store), "sources": self.sources}

    def recall(self, query, limit, allowed):
        found = self.engine.search(query, filters={"user_id": OWNER}, top_k=limit)["results"] if self.sources else []
        return [{"text": row["memory"], "sources": self.sources[str(row["id"])]} for row in found]


SYSTEMS = {"amem": AMem, "mem0": Mem0}


def recall(system, bank, store, base_url, api_key, query, texts, limit):
    state = json.loads(Path(bank).read_text())
    return SYSTEMS[system](Vectors(Embeddings(store, base_url, api_key)), state, texts).recall(query, limit, set(texts))


def moments(source, user, extra=False):
    anchors = [datetime.fromisoformat(item["anchor_time"]) for item in load_questions(source, extra) if item["user"] == user]
    with (source / "records" / f"{user}.jsonl").open() as handle:
        rows = [row for row in map(json.loads, handle) if row["kind"] == "moment" and datetime.fromisoformat(row["end_time"]) <= max(anchors)]
    return sorted(rows, key=lambda row: (datetime.fromisoformat(row["end_time"]), row["id"]))


def build(args, write, user):
    target = args.output / args.system / f"{user}.json"
    if target.exists():
        return
    vectors = Vectors(Embeddings(args.store, os.environ[args.embedding_base_url_name], os.environ[args.embedding_api_key_name]))
    memory, rows, refused = SYSTEMS[args.system](vectors), moments(args.source_dir, user, args.extra), []
    for at, row in enumerate(rows, 1):
        text = record_text(row)
        try:
            memory.add(text, row, source_key(text), write)
        except Exception as error:
            if not isinstance(error.__cause__ or error, BadRequestError):
                raise
            refused.append(source_key(text))
        if at % 100 == 0:
            print(json.dumps({"user": user, "records": at, "of": len(rows)}), flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    partial.write_text(json.dumps({"system": args.system, "model": args.model, "refused": refused, **memory.state()}, ensure_ascii=False))
    partial.rename(target)
    print(json.dumps({"user": user, "finished": len(rows), "refused": len(refused)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build one memory bank per user from the moments in time order, for the AMem and Mem0 agents")
    parser.add_argument("--system", choices=sorted(SYSTEMS), required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Folder for the banks")
    parser.add_argument("--store", type=Path, required=True, help="SQLite file that holds the vectors")
    parser.add_argument("--replies", type=Path, required=True, help="SQLite file that keeps the model replies, so that a stopped build can continue")
    parser.add_argument("--model", default="qwen3.8-flash", help="Model that writes the memories")
    parser.add_argument("--request", type=json.loads, default={"thinking": {"type": "disabled"}}, help="Extra fields of the chat completions request, as JSON")
    parser.add_argument("--base-url-name", default="OPENAI_BASE_URL")
    parser.add_argument("--api-key-name", default="OPENAI_API_KEY")
    parser.add_argument("--embedding-base-url-name", default="EMBEDDING_BASE_URL")
    parser.add_argument("--embedding-api-key-name", default="EMBEDDING_API_KEY")
    parser.add_argument("--extra", action="store_true", help="Also use questions_extra.json. Needs its own --output folder, because these banks can cover more time")
    parser.add_argument("--users", nargs="+")
    parser.add_argument("--workers", type=int, default=8, help="Users built at the same time")
    args = parser.parse_args()
    client = OpenAI(base_url=os.environ[args.base_url_name], api_key=os.environ[args.api_key_name], max_retries=12, timeout=600)
    write = Writer(args.replies, client, args.model, args.request)
    users = args.users or sorted({item["user"] for item in load_questions(args.source_dir, args.extra)})
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(lambda user: build(args, write, user), users))


if __name__ == "__main__":
    main()
