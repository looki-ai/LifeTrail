import json
import re
from pathlib import Path

gold = json.loads(Path("/tests/gold.json").read_text())
path = Path("/app/answer.txt")
text = path.read_text(errors="replace").strip() if path.is_file() and not path.is_symlink() else ""
choice = text[0] if re.fullmatch(r"[A-Z][.)]?", text) else None
Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": float(choice == gold["answer"]), "answered": float(choice in gold["keys"])}))
