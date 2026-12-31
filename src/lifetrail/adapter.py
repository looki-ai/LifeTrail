import json
import shutil
from datetime import datetime
from pathlib import Path

TEMPLATE = Path(__file__).parent / "task-template"
DIFFICULTY = {"questions.json": "hard", "questions_extra.json": "medium"}


def load_questions(source, extra=False):
    names = DIFFICULTY if extra else ["questions.json"]
    return [{**item, "difficulty": DIFFICULTY[name]} for name in names for item in json.loads((Path(source) / name).read_text())]


def instant(value):
    return datetime.fromisoformat(value)


def visible(item, records):
    anchor, query = instant(item["anchor_time"]), item["query_photo"]
    rows = [row for row in records if instant(row["end_time"]) <= anchor]
    return [row for row in rows if query is None or all(photo["id"] != query for photo in row["photos"])]


def renumber(rows):
    photos = {photo["id"]: f"p{at}" for at, photo in enumerate(photo for row in rows for photo in row["photos"])}
    numbered = [{**row, "id": f"r{at}", "photos": [{**photo, "id": photos[photo["id"]]} for photo in row["photos"]]} for at, row in enumerate(rows)]
    return numbered, {row["id"]: f"r{at}" for at, row in enumerate(rows)}


def question_block(item, captions):
    query = [f"Description of the query photograph: {captions[item['query_photo']]}"] if item["query_photo"] else []
    options = [f"{option['key']}. {option['text']}" for option in item["options"]]
    return "\n".join([f"Current time: {item['anchor_time']}", *query, item["question"], *options])


def fill(path, values):
    text = path.read_text()
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    path.write_text(text)


class LifeTrailAdapter:
    def __init__(self, source_dir, output_dir, limit=None, overwrite=False, task_ids=None, extra=False):
        self.source, self.output = Path(source_dir), Path(output_dir)
        self.limit, self.overwrite, self.task_ids, self.extra = limit, overwrite, task_ids, extra
        self.records = {}

    def user_records(self, user):
        if user not in self.records:
            with (self.source / "records" / f"{user}.jsonl").open() as handle:
                self.records = {user: [json.loads(line) for line in handle]}
        return self.records[user]

    def selected(self):
        items = load_questions(self.source, self.extra)
        if self.task_ids:
            unknown = set(self.task_ids) - {item["id"] for item in items}
            if unknown:
                raise ValueError(f"Unknown task ids: {', '.join(sorted(unknown))}")
            items = [item for item in items if item["id"] in self.task_ids]
        return items[: self.limit]

    def write(self, item):
        target, records = self.output / item["id"], self.user_records(item["user"])
        if target.exists() and not self.overwrite:
            return
        rows = visible(item, records)
        if not rows:
            raise ValueError(f"No visible history: {item['id']}")
        rows, numbers = renumber(rows)
        captions = {photo["id"]: photo["description"] for row in records for photo in row["photos"]}
        folder = self.output / f".{item['id']}.partial"
        for path in (folder, target):
            if path.exists():
                shutil.rmtree(path)
        shutil.copytree(TEMPLATE, folder, ignore=shutil.ignore_patterns("__pycache__"))
        with (folder / "environment/records.jsonl").open("w") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (folder / "environment/current_time").write_text(item["anchor_time"] + "\n")
        fill(folder / "instruction.md", {"question": question_block(item, captions)})
        fill(folder / "solution/solve.sh", {"answer": item["answer"]})
        fill(folder / "task.toml", {**{key: item[key] for key in ("id", "task", "modality", "user", "difficulty")}, "visible_records": str(len(rows))})
        (folder / "solution/evidence.json").write_text(json.dumps([numbers[name] for name in item["evidence_ids"] if name in numbers]) + "\n")
        (folder / "tests/gold.json").write_text(json.dumps({"answer": item["answer"], "keys": [option["key"] for option in item["options"]]}) + "\n")
        for name in ("solution/solve.sh", "tests/test.sh"):
            (folder / name).chmod(0o755)
        folder.rename(target)

    def run(self):
        items = sorted(self.selected(), key=lambda item: item["id"])
        for item in items:
            self.write(item)
        return [item["id"] for item in items]
