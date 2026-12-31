import asyncio
import json
import re
import shlex
from collections import Counter
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import bm25s
import httpx
import numpy as np
import Stemmer
import yaml
from harbor.agents.agent_auth_resolution import ModelConnectionSpec, ProviderAccess
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions
from harbor.models.model_api_format import ModelApiFormat
from harbor.models.trajectories.agent import Agent
from harbor.models.trajectories.final_metrics import FinalMetrics
from harbor.models.trajectories.metrics import Metrics
from harbor.models.trajectories.observation import Observation
from harbor.models.trajectories.observation_result import ObservationResult
from harbor.models.trajectories.step import Step
from harbor.models.trajectories.tool_call import ToolCall
from harbor.models.trajectories.trajectory import Trajectory
from openai import APIError, APIStatusError, AsyncOpenAI, OpenAI
from pydantic import Field

from lifetrail import banks, memfit
from lifetrail.embeddings import Embeddings, memory_server, record_text

PROMPTS = yaml.safe_load(Path(__file__).with_name("prompts.yaml").read_text())
QUESTION = re.compile(r"<question>\n(.*)\n</question>", re.DOTALL)
REFUSALS = ("DataInspectionFailed", "data_inspection_failed", "inappropriate content")


def shown(value):
    return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M %a")


def retrieve(query, rows, limit):
    stemmer, index = Stemmer.Stemmer("english"), bm25s.BM25()
    split = lambda texts: bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, return_ids=False, show_progress=False)
    index.index(split([record_text(row) for row in rows]), show_progress=False)
    scores = index.get_scores([word for word in split([query])[0] if word in index.vocab_dict])
    return [rows[at] for at in (-scores).argsort(kind="stable")[:limit]]


def second(value):
    return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M:%S")


def evidence_block(number, row):
    fields = {"Text": row["text"], "Audio": row.get("audio"), "Location": row.get("location"), "Tags": ", ".join(row.get("tags") or []), "End": second(row["end_time"])}
    detail = "\n".join(f"{name}: {value}" for name, value in fields.items() if value)
    return f"Evidence {number}:\nID: {row['id']}\nTimestamp: {second(row['start_time'])}\nSummary: {row['title']}\nDetail: {detail}\n"


def evidence_messages(question, rows):
    prompts = PROMPTS["reader"]
    photos = [(photo, f"Location: {row['location']}, " if row.get("location") else "") for row in rows for photo in row["photos"]]
    shown_photos = "\n".join(f"Evidence {number} (image id={photo['id']} [{place}Timestamp: {second(photo['time'])}])\n{photo['description']}" for number, (photo, place) in enumerate(photos, 1))
    evidence = "\n".join(evidence_block(number, row) for number, row in enumerate(rows, 1))
    user = prompts["evidence_photos_user" if photos else "evidence_user"].format(question=question, evidence=evidence, photos=shown_photos)
    return [{"role": "system", "content": prompts["evidence_system"]}, {"role": "user", "content": user}]


def memory_messages(question, memories):
    prompts, photos, told = PROMPTS["reader"], {}, "\n".join(memory["text"] for memory in memories)
    for rank, memory in enumerate(memories, 1):
        for row in memory["sources"]:
            for photo in row["photos"]:
                photos.setdefault(photo["id"], (photo["description"], prompts["memory_photo"].format(rank=rank, source=row["id"], time=second(photo["time"]), description=photo["description"])))
    shown = json.dumps([{"id": f"m{rank}", "text": memory["text"], "source_ids": [row["id"] for row in memory["sources"]]} for rank, memory in enumerate(memories, 1)], ensure_ascii=False)
    extra = [text for description, text in list(photos.values())[:10] if description not in told]
    return [{"role": "user", "content": "\n".join([prompts["memories"].format(question=question, memories=shown), *extra])}]


def parse_choice(text):
    try:
        value = json.loads(text)
        value = value.get("choice") if isinstance(value, dict) else value
    except ValueError:
        value = text.strip()
    return value[0] if isinstance(value, str) and re.fullmatch(r"[A-Z][.)]?", value) else None


def rejected(error):
    return any(marker in str(error) for marker in REFUSALS)


def tokens(sent, details, written):
    return {"prompt_tokens": sent, "completion_tokens": written, "cached_tokens": details and details.cached_tokens or 0}


async def collect(stream):
    message, calls, details, finish, usage = {"role": "assistant", "content": ""}, {}, {}, None, None
    async for chunk in stream:
        usage = chunk.usage or usage
        for choice in chunk.choices:
            finish, delta = choice.finish_reason or finish, choice.delta.model_dump(exclude_none=True)
            for name in ("content", "reasoning_content", "reasoning"):
                if delta.get(name):
                    message[name] = message.get(name, "") + delta[name]
            for part in delta.get("reasoning_details", []):
                block = details.setdefault((part.get("index"), part["type"]), {})
                block.update({name: block.get(name, "") + value if name in ("text", "summary", "data") else value for name, value in part.items() if value is not None})
            for part in delta.get("tool_calls", []):
                call, function = calls.setdefault(part["index"], {"type": "function", "function": {"name": "", "arguments": ""}}), part.get("function", {})
                call["id"] = part.get("id") or call.get("id")
                call["function"] = {"name": function.get("name") or call["function"]["name"], "arguments": call["function"]["arguments"] + function.get("arguments", "")}
    message.update({name: list(values.values()) for name, values in (("reasoning_details", details), ("tool_calls", calls)) if values})
    return message, finish, tokens(usage.prompt_tokens, usage.prompt_tokens_details, usage.completion_tokens) if usage else {}


def response_items(messages):
    for message in messages:
        if message["role"] == "tool":
            yield {"type": "function_call_output", "call_id": message["tool_call_id"], "output": message["content"]}
        elif message["role"] != "system":
            yield from message.get("output") or [{"role": message["role"], "content": message["content"]}]


async def collect_response(stream):
    items, finish, usage = [], None, None
    async for event in stream:
        if event.type == "response.output_item.done":
            items.append(event.item.model_dump(exclude_none=True))
        elif event.type in ("response.completed", "response.incomplete", "response.failed"):
            finish, usage = {"response.completed": "stop", "response.incomplete": "length"}.get(event.type, "error"), event.response.usage
    message = {"role": "assistant", "output": items, "content": "".join(part.get("text", "") for item in items if item["type"] == "message" for part in item["content"]),
               "reasoning_content": "\n".join(part["text"] for item in items if item["type"] == "reasoning" for part in item["summary"])}
    calls = [{"id": item["call_id"], "type": "function", "function": {"name": item["name"], "arguments": item["arguments"]}} for item in items if item["type"] == "function_call"]
    return {**message, **({"tool_calls": calls} if calls else {})}, finish, tokens(usage.input_tokens, usage.input_tokens_details, usage.output_tokens) if usage else {}


class LifeTrailOptions(AgentOptions):
    reasoning_effort: str | None = Field(default=None, description="Reasoning effort. Omit to answer at temperature 0.")
    api: Literal["chat", "responses"] = Field(default="chat", description="responses keeps the reasoning of OpenAI models between tool calls.")
    request: dict[str, Any] = Field(default_factory=dict, description="Extra fields of the request.")


class LifeTrailAgent(BaseAgent):
    MODEL_CONNECTION = ModelConnectionSpec(
        default_provider="openai",
        agent_provider_access=ProviderAccess(api_key_candidate_names=["OPENAI_API_KEY"], base_url_candidate_names=["OPENAI_BASE_URL"]),
        supported_api_formats=[ModelApiFormat.OPENAI_CHAT_COMPLETIONS],
    )
    capabilities = AgentCapabilities(base_url=True, reasoning_effort=True, atif=True, mcp_servers=True)
    max_tokens, reply_retries, patience = 512, 5, 1800

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps, self.repeated, self.usage = [], Counter(), {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}

    def version(self):
        return "1.0.0"

    async def setup(self, environment):
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    async def records(self, environment):
        path = self.logs_dir / "records.jsonl"
        await environment.download_file("/memory/records.jsonl", path)
        with path.open() as handle:
            rows = [json.loads(line) for line in handle]
        path.unlink()
        return rows

    def required(self, name):
        value = self._get_env(name)
        if not value:
            raise ValueError(f"{name} is not set")
        return value

    def record(self, source, message, **values):
        self.steps.append(Step(step_id=len(self.steps) + 1, source=source, message=message, **values))

    def record_reply(self, reply, **values):
        self.record("agent", reply["content"], reasoning_content=reply.get("reasoning_content") or reply.get("reasoning") or None, **values)

    async def ask(self, client, messages, tools):
        effort, model = self.options.reasoning_effort, self.model_connection.model_id
        if self.options.api == "responses":
            tools = {"tools": [{"type": "function", "strict": False, **tool["function"]} for tool in tools]} if tools else {}
            system = {"instructions": message["content"] for message in messages if message["role"] == "system"}
            body = {**system, "reasoning": {"effort": effort, "summary": "auto"}, "max_output_tokens": self.max_tokens, "include": ["reasoning.encrypted_content"], **self.options.request, **tools}
            return await collect_response(await client.responses.create(model=model, input=list(response_items(messages)), store=False, stream=True, extra_body=body))
        settings = {"reasoning_effort": effort, "max_completion_tokens": self.max_tokens} if effort else {"temperature": 0, "max_tokens": self.max_tokens}
        body = {**settings, **self.options.request, **({"tools": tools} if tools else {})}
        return await collect(await client.chat.completions.create(model=model, messages=messages, stream=True, stream_options={"include_usage": True}, extra_body=body))

    async def complete(self, messages, tools=None):
        connection, counts = self.model_connection, dict.fromkeys(self.usage, 0)
        async with AsyncOpenAI(base_url=connection.execution_base_url, api_key=connection.api_key, max_retries=10, timeout=self.patience) as client:
            for left in range(self.reply_retries, -1, -1):
                try:
                    message, finish, usage = await self.ask(client, messages, tools)
                except (APIError, httpx.TransportError) as error:
                    if isinstance(error, APIStatusError) or rejected(error) or not left:
                        raise
                    self.repeated["broken_replies"] += 1
                    continue
                counts = {key: value + usage.get(key, 0) for key, value in counts.items()}
                if finish in (None, "error"):
                    if not left:
                        raise RuntimeError(f"The reply of {connection.model_id} ended early")
                    self.repeated["broken_replies"] += 1
                elif message["content"] or message.get("tool_calls") or finish == "length":
                    break
                else:
                    self.repeated["empty_replies"] += 1
        self.usage = {key: self.usage[key] + value for key, value in counts.items()}
        return message, Metrics(**counts)

    async def run(self, instruction, environment, context):
        answer, refused = "", False
        try:
            answer = await self.answer(QUESTION.search(instruction)[1], environment)
        except APIError as error:
            refused = rejected(error)
            if not refused:
                raise
        finally:
            context.n_input_tokens, context.n_output_tokens, context.n_cache_tokens = (self.usage[key] for key in ("prompt_tokens", "completion_tokens", "cached_tokens"))
            context.metadata = {"provider_content_rejected": refused, "tool_calls": sum(len(step.tool_calls or []) for step in self.steps), **{name: self.repeated[name] for name in ("empty_replies", "broken_replies")}}
            self.save()
        path = self.logs_dir / "answer.txt"
        path.write_text((parse_choice(answer) or answer) + "\n")
        await environment.upload_file(path, "/app/answer.txt")

    def save(self):
        if self.steps:
            totals = FinalMetrics(total_prompt_tokens=self.usage["prompt_tokens"], total_completion_tokens=self.usage["completion_tokens"], total_cached_tokens=self.usage["cached_tokens"], total_steps=len(self.steps))
            trajectory = Trajectory(session_id=self.session_id, agent=Agent(name=self.name(), version=self.version(), model_name=self.model_name), steps=self.steps, final_metrics=totals)
            (self.logs_dir / "trajectory.json").write_text(trajectory.model_dump_json(exclude_none=True, indent=2))


class Reader(LifeTrailAgent):
    options_model = LifeTrailOptions

    async def answer(self, question, environment):
        messages = await self.messages(question, environment)
        for message in messages:
            self.record(message["role"], message["content"])
        reply, metrics = await self.complete(messages)
        self.record_reply(reply, metrics=metrics)
        return reply["content"]


class NoEvidence(Reader):
    @staticmethod
    def name():
        return "no-evidence"

    async def messages(self, question, environment):
        return [{"role": "user", "content": question + "\n" + PROMPTS["reader"]["only_key"]}]


class Summaries(Reader):
    @staticmethod
    def name():
        return "summaries"

    async def messages(self, question, environment):
        return evidence_messages(question, [row for row in await self.records(environment) if row["kind"] in ("daily", "weekly")])


class GoldOptions(LifeTrailOptions):
    dataset: Path = Field(description="Folder with the generated tasks. The reference record ids are read from solution/evidence.json.")


class GoldEvidence(Reader):
    options_model = GoldOptions

    @staticmethod
    def name():
        return "gold-evidence"

    async def messages(self, question, environment):
        wanted = set(json.loads((self.options.dataset / environment.environment_name / "solution/evidence.json").read_text()))
        return evidence_messages(question, [row for row in await self.records(environment) if row["id"] in wanted])


@lru_cache
def shared_embeddings(vectors, base_url, api_key):
    return Embeddings(vectors, base_url, api_key, concurrency=12)


class RetrievalOptions(LifeTrailOptions):
    top_k: int = Field(default=10, description="Number of retrieved records.")
    retriever: Literal["dense", "bm25"] = Field(default="dense", description="dense needs vectors and the endpoint and key of the embedding model.")
    vectors: Path | None = Field(default=None, description="SQLite file written by lifetrail-embed.")
    embedding_api_key_name: str = Field(default="EMBEDDING_API_KEY", description="Environment variable with the key of the embedding model.")
    embedding_base_url_name: str = Field(default="EMBEDDING_BASE_URL", description="Environment variable with the endpoint of the embedding model.")


class NaiveRAG(Reader):
    options_model = RetrievalOptions

    @staticmethod
    def name():
        return "naive-rag"

    async def search(self, query, rows):
        if self.options.retriever == "bm25":
            return retrieve(query, rows, self.options.top_k)
        embeddings = shared_embeddings(self.options.vectors, self.required(self.options.embedding_base_url_name), self.required(self.options.embedding_api_key_name))
        return await embeddings.search(query, rows, self.options.top_k)

    async def messages(self, question, environment):
        rows = [row for row in await self.records(environment) if row["kind"] == "moment"]
        chosen = await self.search(question + "\n" + PROMPTS["reader"]["only_key"], rows)
        memories = json.dumps([{"id": row["id"], "text": record_text(row), "source_ids": [row["id"]]} for row in chosen], ensure_ascii=False)
        return [{"role": "user", "content": PROMPTS["reader"]["memories"].format(question=question, memories=memories)}]


class BankOptions(RetrievalOptions):
    banks: Path = Field(description="Folder written by lifetrail-bank.")


class MemoryBank(NaiveRAG):
    options_model = BankOptions
    system = ""

    async def recalled(self, question, environment):
        rows = [row for row in await self.records(environment) if row["kind"] == "moment"]
        texts, owner = {record_text(row): row for row in rows}, environment.environment_name.split("-")[0]
        keyed = {banks.source_key(text): text for text in texts}
        found = await asyncio.to_thread(banks.recall, self.system, self.options.banks / self.system / f"{owner}.json", self.options.vectors, self.required(self.options.embedding_base_url_name),
                                        self.required(self.options.embedding_api_key_name), question + "\n" + PROMPTS["reader"]["only_key"], keyed, self.options.top_k)
        return [{**memory, "sources": sorted((texts[keyed[name]] for name in memory["sources"]), key=lambda row: int(row["id"][1:]))} for memory in found]


class AMem(MemoryBank):
    system = "amem"

    @staticmethod
    def name():
        return "amem"

    async def messages(self, question, environment):
        notes = await self.recalled(question, environment)
        return [{"role": "user", "content": PROMPTS["reader"]["notes"].format(question=question, memories="\n".join(note["text"] for note in notes))}]


class Mem0(MemoryBank):
    system = "mem0"

    @staticmethod
    def name():
        return "mem0"

    async def messages(self, question, environment):
        return memory_messages(question, await self.recalled(question, environment))


class MemFitOptions(LifeTrailOptions):
    top_k: int = Field(default=10, description="Number of retrieved segments and summaries.")
    source: Path = Field(description="Clone of the MemFit repository.")
    vectors: Path = Field(description="SQLite file that keeps the vectors of the segments.")
    replies: Path = Field(description="SQLite file that keeps the summaries.")
    summary_model: str = Field(default="qwen3.8-flash", description="Model that writes the summaries.")
    summary_request: dict[str, Any] = Field(default_factory=lambda: {"thinking": {"type": "disabled"}}, description="Extra fields of the summary requests.")
    summary_api_key_name: str = Field(default="OPENAI_API_KEY", description="Environment variable with the key of the summary model.")
    summary_base_url_name: str = Field(default="OPENAI_BASE_URL", description="Environment variable with the endpoint of the summary model.")


class MemFit(Reader):
    options_model = MemFitOptions

    @staticmethod
    def name():
        return "memfit"

    async def messages(self, question, environment):
        rows = [row for row in await self.records(environment) if row["kind"] == "moment"]
        by_id, now = {row["id"]: row for row in rows}, datetime.fromisoformat(re.match(r"Current time: (\S+)", question)[1])
        client = OpenAI(base_url=self.required(self.options.summary_base_url_name), api_key=self.required(self.options.summary_api_key_name), max_retries=12, timeout=600)
        write = banks.Writer(self.options.replies, client, self.options.summary_model, self.options.summary_request)
        found = await asyncio.to_thread(memfit.recall, self.options.source, self.options.vectors, write, question + "\n" + PROMPTS["reader"]["only_key"], now, rows, {row["id"]: record_text(row) for row in rows}, self.options.top_k)
        return memory_messages(question, [{**memory, "sources": [by_id[name] for name in memory["sources"]]} for memory in found])


class AgenticOptions(LifeTrailOptions):
    max_tool_calls: int = Field(default=15, description="Tool calls per question before the model has to answer.")
    retriever: Literal["hybrid", "bm25"] = Field(default="hybrid", description="hybrid joins dense embeddings and BM25 as in the paper. bm25 uses the memory server of the task.")
    vectors: Path | None = Field(default=None, description="SQLite file written by lifetrail-embed.")
    embedding_api_key_name: str = Field(default="EMBEDDING_API_KEY", description="Environment variable with the key of the embedding model.")
    embedding_base_url_name: str = Field(default="EMBEDDING_BASE_URL", description="Environment variable with the endpoint of the embedding model.")


class HybridIndex(memory_server.Index):
    candidates, constant = 20, 60

    def __init__(self, index, texts, embeddings):
        self.positions, self.bm25, self.embeddings = index.positions, index.bm25, embeddings
        self.vectors = np.stack([embeddings.saved(text) for text in texts])

    def search(self, query, allowed, limit):
        width, scores = max(limit, self.candidates), Counter()
        order = np.argsort(-(self.vectors @ self.embeddings.saved(query)), kind="stable")
        dense = [self.positions[at] for at in order if self.positions[at] in allowed][:width]
        for found in (dense, super().search(query, allowed, width)):
            scores.update({position: 1 / (self.constant + rank) for rank, position in enumerate(found, 1)})
        return [position for position, _ in scores.most_common(limit)]


class AgenticRAG(LifeTrailAgent):
    options_model = AgenticOptions
    offered = ("moment_search", "memory_file_reader")
    max_tokens = 5000
    max_prompt_tokens = 2000000
    max_final_turns = 3

    @staticmethod
    def name():
        return "agentic-rag"

    def system(self, rows, now):
        prompts, floor = PROMPTS["agentic"], now - timedelta(hours=48)
        moments = [row for row in rows if row["kind"] == "moment"]
        recent = [f"{shown(row['start_time'])} - {shown(row['end_time'])}: {row['text']}" for row in moments[-20:] if datetime.fromisoformat(row["start_time"]) >= floor]
        located = [row["location"] for row in moments if row.get("location")]
        return prompts["system"].format(recent_moments="\n".join(recent) or prompts["no_history"],
            user_time=now.strftime("%Y-%m-%d %H:%M %a"), cutoff_time=shown(moments[-1]["end_time"]) if moments else prompts["no_history"],
            user_location=located[-1] if located else prompts["no_location"])

    async def answer(self, question, environment):
        now, prompts = datetime.fromisoformat(re.match(r"Current time: (\S+)", question)[1]), PROMPTS["agentic"]
        self.server = next(server.command for server in self.mcp_servers if server.name == "memory")
        self.memory = await self.hybrid_memory(environment) if self.options.retriever == "hybrid" else None
        served = json.loads((await environment.exec(f"{self.server} tools")).stdout)
        tools = {tool["name"]: {"type": "function", "function": tool} for tool in served if tool["name"] in self.offered}
        messages = [{"role": "system", "content": self.system(await self.records(environment), now)}, {"role": "user", "content": question}]
        for message in messages:
            self.record(message["role"], message["content"])
        used, searched, final_turns = 0, False, 0
        while True:
            exhausted = used >= self.options.max_tool_calls or self.usage["prompt_tokens"] >= self.max_prompt_tokens
            if exhausted:
                final_turns += 1
                messages.append({"role": "user", "content": prompts["force_answer"]})
                self.record("user", prompts["force_answer"])
            available = [tool for name, tool in tools.items() if name != "memory_file_reader" or searched]
            reply, metrics = await self.complete(messages, available)
            if final_turns == self.max_final_turns or not reply.get("tool_calls"):
                self.record_reply(reply, metrics=metrics)
                return reply["content"]
            messages.append(reply)
            calls, results = [], []
            for call in reply["tool_calls"]:
                name, text, failed, arguments = call["function"]["name"], prompts["not_executed"], True, call["function"]["arguments"] or "{}"
                if used < self.options.max_tool_calls and not exhausted:
                    used += 1
                    text, failed, arguments = await self.use(environment, name, arguments)
                    searched = searched or name == "moment_search" and not failed and text.startswith("{")
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
                calls.append(ToolCall(tool_call_id=call["id"], function_name=name, arguments=arguments if isinstance(arguments, dict) else {"raw": arguments}))
                results.append(ObservationResult(source_call_id=call["id"], content=text, extra={"failed": failed}))
            self.record_reply(reply, tool_calls=calls, observation=Observation(results=results), metrics=metrics)

    async def hybrid_memory(self, environment):
        memory = memory_server.Memory(environment.environment_dir)
        self.embeddings = shared_embeddings(self.options.vectors, self.required(self.options.embedding_base_url_name), self.required(self.options.embedding_api_key_name))
        texts = [memory.moment_text(memory.records[at]) for at in memory.moments.positions]
        await asyncio.gather(*map(self.embeddings.embed, texts))
        memory.moments = HybridIndex(memory.moments, texts, self.embeddings)
        return memory

    async def search(self, arguments):
        queries = arguments.get("sub_queries") or [{"keywords": arguments.get("user_query")}] if isinstance(arguments, dict) else []
        words = [query["keywords"].strip() for query in queries if isinstance(query, dict) and isinstance(query.get("keywords"), str)]
        await asyncio.gather(*(self.embeddings.embed(word) for word in words if word))
        return self.memory.call("moment_search", arguments)

    async def use(self, environment, name, arguments):
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return PROMPTS["agentic"]["bad_arguments"].format(tool=name), True, arguments
        if self.memory and name == "moment_search":
            return *await self.search(parsed), parsed
        result = await environment.exec(f"{self.server} call {shlex.quote(name)} {shlex.quote(json.dumps(parsed, ensure_ascii=False))}")
        if result.return_code not in (0, 1) or not result.stdout:
            raise RuntimeError(f"The memory tool stopped with code {result.return_code}: {result.stdout or result.stderr}")
        return result.stdout.rstrip("\n"), result.return_code == 1, parsed
