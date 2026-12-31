import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI

from lifetrail.adapter import TEMPLATE, load_questions

spec = importlib.util.spec_from_file_location("lifetrail_memory_server", TEMPLATE / "environment/memory_server.py")
memory_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory_server)

MODEL, DIMENSIONS, INPUT_CHARACTERS = "doubao-embedding-vision-251215", 2048, 12000
RECORD_CHARACTERS = 24000


def record_text(row):
    photos = ["Image: " + photo["description"] for photo in row["photos"]]
    fields = {**row, "text": "\n".join(filter(None, [row["text"], *photos])), "tags": ", ".join(row.get("tags") or [])}
    keys = ("start_time", "end_time", "title", "text", "audio", "location", "tags")
    return "\n".join(f"{key}: {fields[key]}" for key in keys if fields.get(key))[:RECORD_CHARACTERS]


class Embeddings:
    def __init__(self, store, base_url, api_key, concurrency=4, rate=None):
        self.store = sqlite3.connect(store, timeout=120)
        self.store.execute("PRAGMA journal_mode=WAL")
        self.store.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=12, timeout=120)
        self.slots, self.gap, self.next = asyncio.Semaphore(concurrency), 1 / rate if rate else 0, 0.0

    @staticmethod
    def key(text):
        return hashlib.sha256(f"{MODEL}\n{DIMENSIONS}\n{text[:INPUT_CHARACTERS]}".encode()).hexdigest()

    def saved(self, text):
        row = self.store.execute("SELECT vector FROM vectors WHERE key = ?", (self.key(text),)).fetchone()
        return np.frombuffer(row[0], dtype=np.float32) if row else None

    async def embed(self, text):
        vector = self.saved(text)
        if vector is not None:
            return vector
        async with self.slots:
            self.next = max(self.next + self.gap, time.monotonic())
            await asyncio.sleep(self.next - time.monotonic())
            response = await self.client.embeddings.create(model=MODEL, input=text[:INPUT_CHARACTERS], dimensions=DIMENSIONS, encoding_format="float")
        vector = np.asarray(response.data[0].embedding, dtype=np.float32)
        vector /= np.linalg.norm(vector)
        with self.store:
            self.store.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)", (self.key(text), vector.tobytes()))
        return vector

    async def search(self, query, rows, limit):
        target, *vectors = await asyncio.gather(self.embed(query), *(self.embed(record_text(row)) for row in rows))
        return [rows[at] for at in np.argsort(-(np.stack(vectors) @ target), kind="stable")[:limit]]


def pending(source, users=None, extra=False):
    last = {}
    for item in load_questions(source, extra):
        last[item["user"]] = max(last.get(item["user"], item["anchor_time"]), item["anchor_time"], key=datetime.fromisoformat)
    for user in users or sorted(last):
        with (source / "records" / f"{user}.jsonl").open() as handle:
            for row in map(json.loads, handle):
                if row["kind"] == "moment" and datetime.fromisoformat(row["end_time"]) <= datetime.fromisoformat(last[user]):
                    yield memory_server.Memory.moment_text(row)
                    yield record_text(row)


async def fill(args):
    embeddings = Embeddings(args.store, os.environ[args.base_url_name], os.environ[args.api_key_name], args.concurrency, args.rate)
    texts = [text for text in dict.fromkeys(pending(args.source_dir, args.users, args.extra)) if embeddings.saved(text) is None]
    print(json.dumps({"missing": len(texts)}), flush=True)
    started = time.monotonic()
    for at in range(0, len(texts), 500):
        await asyncio.gather(*map(embeddings.embed, texts[at : at + 500]))
        print(json.dumps({"done": min(at + 500, len(texts)), "of": len(texts), "minutes": round((time.monotonic() - started) / 60, 1)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Embed the searchable records once, for AgenticRAG and NaiveRAG")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True, help="SQLite file that holds the vectors")
    parser.add_argument("--api-key-name", default="EMBEDDING_API_KEY", help="Environment variable with the key of the embedding model")
    parser.add_argument("--base-url-name", default="EMBEDDING_BASE_URL", help="Environment variable with its OpenAI-compatible endpoint")
    parser.add_argument("--extra", action="store_true", help="Also use questions_extra.json")
    parser.add_argument("--users", nargs="+", help="Only the records of these users, in this order")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--rate", type=float, default=3, help="Requests per second")
    asyncio.run(fill(parser.parse_args()))


if __name__ == "__main__":
    main()
