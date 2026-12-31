import argparse
from pathlib import Path

from lifetrail.adapter import LifeTrailAdapter


def main():
    parser = argparse.ArgumentParser(description="Generate Harbor tasks for LifeTrail")
    parser.add_argument("--source-dir", type=Path, required=True, help="Folder with questions.json and records/<user>.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder to write the tasks into")
    parser.add_argument("--limit", type=int, help="Generate only the first N tasks")
    parser.add_argument("--overwrite", action="store_true", help="Replace task folders that already exist")
    parser.add_argument("--task-ids", nargs="+", help="Generate only these tasks, for example u000-q0000")
    parser.add_argument("--extra", action="store_true", help="Also use questions_extra.json")
    args = parser.parse_args()
    adapter = LifeTrailAdapter(args.source_dir, args.output_dir, args.limit, args.overwrite, args.task_ids, args.extra)
    print(f"Wrote {len(adapter.run())} tasks to {args.output_dir}")


if __name__ == "__main__":
    main()
