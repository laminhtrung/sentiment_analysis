import json
from typing import List, Dict, Any
from torch.utils.data import Dataset


def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        # JSON list
        if first_char == "[":
            return list(json.load(f))

        # JSONL
        data = []
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
        return data


class SALVCDataset(Dataset):
    """
    Compatible with data format:
    {
      "video_id": "...",
      "timestamp": 7.0,
      "target": "...",
      "context": [{"text": "...", "time_offset": 2}, ...],
      "label": 0
    }
    """

    def __init__(self, path: str, max_ctx: int) -> None:
        self.items: List[Dict[str, Any]] = []
        data = load_json_or_jsonl(path)

        for obj in data:
            target = obj["target"]
            label = int(obj.get("label", 0))

            # context -> contexts (list[str])
            raw_ctx = obj.get("context", obj.get("contexts", []))
            contexts: List[str] = []

            if isinstance(raw_ctx, list) and raw_ctx:
                if isinstance(raw_ctx[0], dict):
                    contexts = [
                        c.get("text", "")
                        for c in raw_ctx
                        if c.get("text", "")
                    ]
                else:
                    contexts = [str(c) for c in raw_ctx]

            contexts = contexts[:max_ctx]

            video_id = str(obj.get("video_id", ""))
            timestamp = str(obj.get("timestamp", ""))
            sample_id = obj.get("id", f"{video_id}_{timestamp}")

            self.items.append({
                "id": sample_id,
                "video_id": video_id,
                "timestamp": timestamp,
                "target": target,
                "contexts": contexts,
                "label": label,
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]
