import os
import json
from datetime import datetime
from typing import Dict, Any

class JsonlLogger:
    def __init__(self, log_dir: str, name: str = "train") -> None:
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, f"{name}_{ts}.jsonl")

    def log(self, payload: Dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
