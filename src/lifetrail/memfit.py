import hashlib
import json
import sqlite3
import sys
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"
SEARCH = {"scan_top_k": 60, "rerank": True, "rerank_pool": 80, "context_window": 1, "expand_summaries": 5, "prf_docs": 2, "use_notes": True, "note_mode": "compete", "note_slots": 0}
GAP, SUMMARIES, FILES = 300.0, 60, ["*.json", "*.txt", "model.safetensors"]
ONE_AT_A_TIME = threading.Lock()


def upstream(source):
    folder = Path(source) / "memfit"
    if not (folder / "memory_layer.py").exists():
        raise FileNotFoundError(f"{folder} is not a clone of MemFit")
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
    import encoders
    import group_summaries
    import memory_layer
    import rlm_controller

    return encoders, group_summaries, memory_layer, rlm_controller


class SavedEmbedder:
    def __init__(self, native, store):
        self.native, self.store = native, store

    def __getattr__(self, name):
        return getattr(self.native, name)

    def batch_embed(self, texts):
        keys = [hashlib.sha256(f"{EMBEDDING}\n{text}".encode()).hexdigest() for text in texts]
        saved = {key: self.store.execute("SELECT vector FROM vectors WHERE key = ?", (key,)).fetchone() for key in keys}
        missing = {key: text for key, text in zip(keys, texts) if saved[key] is None}
        if missing:
            for key, vector in zip(missing, self.native.batch_embed(list(missing.values()))):
                if vector is None:
                    raise RuntimeError("MemFit could not embed a text")
                saved[key] = (np.asarray(vector, dtype=np.float32).tobytes(),)
            with self.store:
                self.store.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", [(key, saved[key][0]) for key in missing])
        return [np.frombuffer(saved[key][0], dtype=np.float32).copy() for key in keys]

    def embed(self, text):
        return self.batch_embed([text])[0]


def episodes_of(layers, rows, texts, config):
    turns = [{"text": texts[row["id"]], "timestamp": row["start_time"], "dia_id": row["id"], "speaker": "Unknown", "image_path": next((photo["id"] for photo in row["photos"]), None)} for row in rows]
    sessions, previous, session = {}, None, 0
    for turn in turns:
        now = datetime.fromisoformat(turn["timestamp"])
        session += previous is not None and (now - previous).total_seconds() > GAP
        sessions[turn["dia_id"]], previous = session, now
    for group in layers.segment_utterances_into_episodes(turns, config):
        names = [turn["dia_id"] for turn in group]
        yield layers.MemoryObject.from_utterances(group, source="lifetrail", id="ep-" + hashlib.sha256(json.dumps(names).encode()).hexdigest()[:24],
                                                  metadata={"session_id": sessions[names[0]], "session_datetime": group[0]["timestamp"]})


def packed(layer, found, read, excerpts):
    episodes, summaries = {episode.id: episode for episode in layer.all_episodes()}, {note.id: note for note in read.notes}
    memories, places = [], {}
    for row in found["retrieval_detail"]:
        if row.get("kind") == "note":
            members = sorted((episodes[name] for name in summaries[row["note_id"]].provenance), key=lambda episode: episode.global_seq)
            shown = members[:: max(1, len(members) // excerpts)][:excerpts]
            memories.append({"text": summaries[row["note_id"]].render(), "sources": list(dict.fromkeys(name for episode in shown for name in episode.evidence_ids))})
        else:
            episode = episodes[row["episode_id"]]
            places[episode.id] = len(memories)
            memories.append({"text": episode.raw_text, "sources": list(dict.fromkeys(episode.evidence_ids))})
    for episode in read.episodes:
        near = [name for name in places if episodes[name].metadata["session_id"] == episode.metadata["session_id"] and abs(episodes[name].global_seq - episode.global_seq) <= SEARCH["context_window"]]
        if episode.id not in places and near:
            memory = memories[places[min(near, key=lambda name: (abs(episodes[name].global_seq - episode.global_seq), places[name]))]]
            memory["text"] += "\n" + episode.raw_text
            memory["sources"] = list(dict.fromkeys(memory["sources"] + episode.evidence_ids))
    return memories


def recall(source, vectors, write, query, now, rows, texts, limit):
    import sentence_transformers
    from huggingface_hub import snapshot_download

    with ONE_AT_A_TIME:
        encoders, group_summaries, layers, controllers = upstream(source)
        embedding, reranker = (snapshot_download(name, revision=revision, allow_patterns=FILES) for name, revision in (EMBEDDING, RERANKER))
        encoders.configure_reranker(reranker)
        store = sqlite3.connect(vectors, timeout=120)
        store.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        config = layers.MemoryConfig()
        config.embedding_model, config.enable_multimodal, config.temporal_gap_seconds = embedding, False, GAP
        model = SimpleNamespace(get_completion=lambda prompt, temperature=0.0, max_tokens=200, role="": write([{"role": "user", "content": prompt}], max_tokens=max_tokens))
        layer = layers.RecursiveMemoryLayer(config, model)
        layer._embedder = SavedEmbedder(layer._embedder, store)
        rows = sorted(rows, key=lambda row: (datetime.fromisoformat(row["start_time"]), int(row["id"][1:])))
        episodes = list(episodes_of(layers, rows, texts, config))
        for episode, vector in zip(episodes, layer._embedder.batch_embed([episode.raw_text for episode in episodes])):
            episode.embedding = vector
            layer.insert(episode)
        group_summaries.summarise_groups(layer, model, method="segment", max_groups=SUMMARIES)
        controller, read = controllers.RLMController(layer, controllers.RLMConfig(top_k_episodes=limit, **SEARCH)), SimpleNamespace(episodes=[], notes=[])

        def capture(question, episodes, llm, notes=None, **_):
            read.episodes, read.notes = list(episodes), list(notes or [])
            return {"answer": "", "prompt_chars": 0, "n_images": 0}

        controller.reader.read = capture
        found = controller.retrieve(query, now=now)
        encoders.final_check(True)
        store.close()
        return packed(layer, found, read, group_summaries.MAX_EXCERPTS)
