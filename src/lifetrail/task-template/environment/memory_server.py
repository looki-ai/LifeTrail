import asyncio
import json
import re
import sys
from calendar import monthrange
from datetime import datetime
from pathlib import Path

import bm25s
import numpy as np
import Stemmer
import yaml
from jsonschema import ValidationError, validate
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

CONFIG = yaml.safe_load(Path(__file__).with_name("tools.yaml").read_text())
LIMITS, MESSAGES = CONFIG["limits"], CONFIG["messages"]
DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})(?: (\d{2}):(\d{2}))?")
STEMMER = Stemmer.Stemmer("english")


def shown(value):
    return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M %a")


def tokens(texts):
    return bm25s.tokenize(texts, stopwords="en", stemmer=STEMMER, return_ids=False, show_progress=False)


class Index:
    def __init__(self, positions, texts):
        self.positions = positions
        self.bm25 = bm25s.BM25()
        if positions:
            self.bm25.index(tokens(texts), show_progress=False)

    def search(self, query, allowed, limit):
        mask = np.array([position in allowed for position in self.positions], dtype=bool)
        words = [word for word in tokens([query])[0] if word in self.bm25.vocab_dict] if mask.any() else []
        if not words:
            return []
        scores = np.where(mask, self.bm25.get_scores(words), 0)
        return [self.positions[at] for at in np.argsort(-scores, kind="stable")[:limit] if scores[at] > 0]


class Memory:
    def __init__(self, folder):
        self.now = datetime.fromisoformat((folder / "current_time").read_text().strip())
        with (folder / "records.jsonl").open() as handle:
            self.records = [json.loads(line) for line in handle]
        self.spans = [(datetime.fromisoformat(row["start_time"]), datetime.fromisoformat(row["end_time"])) for row in self.records]
        moments = [at for at, row in enumerate(self.records) if row["kind"] == "moment"]
        recaps = [at for at, row in enumerate(self.records) if row["kind"] in ("daily", "weekly")]
        self.moments = Index(moments, [self.moment_text(self.records[at]) for at in moments])
        self.recaps = Index(recaps, [self.records[at]["text"] for at in recaps])

    @staticmethod
    def moment_text(row):
        location = f", {row['location']}" if row.get("location") and row["location"].lower() != "unknown" else ""
        return f"{row['title']}, {row['text']}"[:LIMITS["index_characters"] - len(location)] + location

    def instant(self, value):
        if not value or not value.strip():
            return None
        match = DATE.fullmatch(value.strip())
        if not match:
            raise ValueError(MESSAGES["bad_date"].format(value=value))
        year, month, day, hour, minute = (int(part or 0) for part in match.groups())
        month = min(max(month, 1), 12)
        return datetime(year, month, min(max(day, 1), monthrange(year, month)[1]), min(hour, 23), min(minute, 59), tzinfo=self.now.tzinfo)

    def within(self, positions, start, end):
        start, end = self.instant(start), self.instant(end)
        if start and end and start > end:
            raise ValueError(MESSAGES["bad_range"])
        return [at for at in positions if (end is None or self.spans[at][0] < end) and (start is None or self.spans[at][1] > start)]

    def moment_search(self, user_query, sub_queries):
        queries = sub_queries or [{"sub_query": user_query, "keywords": user_query}]
        limit, found = LIMITS["moments"] // len(queries), set()
        for query in queries:
            allowed = self.within(self.moments.positions, query.get("start_date"), query.get("end_date"))
            keywords = (query.get("keywords") or "").strip()
            found.update(self.moments.search(keywords, set(allowed), limit) if keywords else allowed[:limit])
        return json.dumps({at: self.moment(at) for at in sorted(found)}, ensure_ascii=False) if found else MESSAGES["no_moments"]

    def moment(self, at):
        row = self.records[at]
        result = {"start_time": shown(row["start_time"]), "end_time": shown(row["end_time"]), "location": row.get("location") or "Unknown", "description": row["text"]}
        if row.get("audio"):
            result["audio_summary"] = row["audio"]
        return {**result, "media_type": "audio" if row.get("audio") and not row["photos"] else "visual"}

    def event_recap_search(self, event_types, start_date, end_date, query=None):
        kinds = {kind.lower() for kind in event_types}
        allowed = [at for at in self.within(self.recaps.positions, start_date, end_date) if self.records[at]["kind"] in kinds]
        found = self.recaps.search(query, set(allowed), LIMITS["recaps"]) if query and query.strip() else allowed[:LIMITS["recaps"]]
        rows = [self.records[at] for at in found]
        results = [{"type": row["kind"].upper(), "start_time": shown(row["start_time"]), "end_time": shown(row["end_time"]), "content": row["text"]} for row in rows]
        return json.dumps(results, ensure_ascii=False) if results else MESSAGES["no_events"]

    def memory_file_reader(self, purpose, selected_indices, reason=""):
        moments = set(self.moments.positions)
        chosen = sorted({int(at) for at in selected_indices if at in moments})
        if not chosen:
            raise ValueError(MESSAGES["no_sources"])
        photos = [(at, photo) for at in chosen for photo in self.records[at]["photos"]]
        if len(photos) > LIMITS["photos"]:
            ranked = Index(list(range(len(photos))), [photo["description"] for _, photo in photos])
            order = ranked.search(purpose, set(ranked.positions), LIMITS["photos"])
            order += [at for at in ranked.positions if at not in order]
            photos = [photos[at] for at in sorted(order[:LIMITS["photos"]])]
        parts = [MESSAGES["photo"].format(index=at, time=shown(photo["time"]), description=photo["description"]) for at, photo in photos]
        parts += [MESSAGES["audio"].format(index=at, summary=self.records[at]["audio"]) for at in chosen if self.records[at].get("audio")]
        return "\n\n".join(parts) or MESSAGES["no_content"]

    def tools(self):
        current = self.now.strftime("%Y-%m-%d %H:%M %a")
        return [{**tool, "description": tool["description"].replace("{current_query_time}", current)} for tool in CONFIG["tools"]]

    def call(self, name, arguments):
        schema = next((tool["parameters"] for tool in CONFIG["tools"] if tool["name"] == name), None)
        try:
            if schema is None:
                raise ValueError(MESSAGES["unknown_tool"])
            validate(arguments, schema)
            return getattr(self, name)(**arguments), False
        except (ValueError, ValidationError) as error:
            return MESSAGES["tool_error"].format(tool=name, error=getattr(error, "message", str(error))[:LIMITS["error_characters"]]), True


def serve(memory):
    async def list_tools(context, params):
        return types.ListToolsResult(tools=[types.Tool(name=tool["name"], description=tool["description"], input_schema=tool["parameters"]) for tool in memory.tools()])

    async def call_tool(context, params):
        text, failed = memory.call(params.name, params.arguments or {})
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=failed)

    async def run():
        server = Server("memory", version=CONFIG["version"], on_list_tools=list_tools, on_call_tool=call_tool)
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())

    asyncio.run(run())


def main():
    command, *rest = sys.argv[1:] or ["serve"]
    memory = Memory(Path("/memory"))
    if command == "serve":
        serve(memory)
    elif command == "tools":
        print(json.dumps(memory.tools(), ensure_ascii=False))
    elif command == "call" and len(rest) == 2:
        text, failed = memory.call(rest[0], json.loads(rest[1]))
        print(text)
        sys.exit(int(failed))
    else:
        sys.exit("usage: lifetrail-memory [serve | tools | call TOOL JSON]")


if __name__ == "__main__":
    main()
