"""Offline Qwen2-VL inference for CurricuVLM. One GPU model, independent requests.

Launch with the inference environment's Python and --model-dir, --queue-dir.
Use a fresh queue for each server. Create the file STOP there to end the loop.
The training environment imports only the file client, never transformers.
"""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from PIL import Image


AREAS = ("front", "front-left", "left", "behind-left", "behind", "behind-right", "right", "front-right")
EVENT_PROMPT = (
    "Three overhead snapshots in time order, top to bottom. Traffic flows to the right. "
    "The red ego car's arrow marks its heading. Blue marks a stationary vehicle or pedestrian. "
    "Road edges are solid white. Event: {event}. Describe the red car's motion and the "
    "nearest hazard relative to the driver. Use only visible evidence. Limit: 20 words."
)
REVIEW_PROMPT = (
    "Review these recent driving incidents. Identify the recurring spatial risk to the ego "
    "car, explain the observed driving weakness and recommend one training scenario for the "
    "ego car. Keep the other participant stationary. Use three short sentences.\n{reports}"
)
AREA_PROMPT = (
    "Which single direction of a stationary obstacle relative to the ego car should the next "
    "training scenario target? Use the incidents and recommendation. Answer only the digit. "
    + ", ".join(f"{idx} = {area}" for idx, area in enumerate(AREAS, start=1))
)


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def query(queue: Path, server_id: str, events: list[dict], *, timeout: float = 600.0) -> dict:
    """Match a reply to this request and this server instance. Never reuse an analysis."""
    def check_server():
        if (queue / "STOP").exists() or not (queue / "ready.json").exists():
            raise RuntimeError("CurricuVLM server stopped before analysis completed")

    check_server()
    key = uuid4().hex
    request = queue / f"request-{key}.json"
    reply = queue / f"reply-{key}.json"
    try:
        write_json(request, {"server_id": server_id, "request_id": key, "events": events})
        deadline = time.monotonic() + timeout
        while not reply.is_file():
            check_server()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"CurricuVLM inference timed out: {key}")
            time.sleep(0.1)
        result = _read(reply)
    finally:
        request.unlink(missing_ok=True)
        reply.unlink(missing_ok=True)
    if not isinstance(result, dict) or result.get("request_id") != key or result.get("server_id") != server_id:
        raise RuntimeError("Mismatched CurricuVLM response")
    if "error" in result:
        raise RuntimeError(result["error"])
    reports = result.get("reports")
    review = result.get("review")
    if (not isinstance(reports, list) or len(reports) != len(events)
            or not all(isinstance(report, str) and report.strip() for report in reports)
            or not isinstance(review, str) or not review.strip() or result.get("critical_area") not in AREAS):
        raise ValueError("Incomplete CurricuVLM analysis")
    return result


class LocalVLM:
    def __init__(self, model_dir: Path, queue: Path):
        os.environ.update(
            HF_HOME=str(queue / "hf-cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false",
        )
        import torch
        import transformers
        from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The local VLM requires a CUDA device with bf16 support")
        torch.set_num_threads(1)
        self.torch = torch
        self.processor = Qwen2VLProcessor.from_pretrained(model_dir, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa",
        ).eval()
        self.model.generation_config.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=50)
        self.metadata = {
            "model": "Qwen/Qwen2-VL-2B-Instruct", "license": "Apache-2.0",
            "model_files_sha256": {p.name: _digest(p) for p in sorted(model_dir.iterdir()) if p.is_file()},
            "server_sha256": _digest(Path(__file__)), "transformers": transformers.__version__,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "dtype": "bfloat16",
            "greedy": True, "event_tokens": 56, "review_tokens": 96, "inference_batch_size": 4,
            "event_prompt": EVENT_PROMPT, "review_prompt": REVIEW_PROMPT,
            "critical_area_prompt": AREA_PROMPT, "areas": AREAS,
        }

    def _chat(self, messages: list[dict]) -> str:
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _generate(self, texts: list[str], images: list[Image.Image] | None, tokens: int) -> list[str]:
        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda:0")
        output = self.model.generate(**batch, max_new_tokens=tokens, do_sample=False)
        decoded = self.processor.batch_decode(output[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        return [s.strip() for s in decoded]

    def analyse(self, events: list[dict]) -> dict:
        """Visual incident reports, then text-only review and constrained sector decoding."""
        if not 1 <= len(events) <= 20:
            raise ValueError("Expected 1 to 20 incidents")
        reports = []
        with self.torch.inference_mode():
            batch_size = self.metadata["inference_batch_size"]
            for i in range(0, len(events), batch_size):
                texts = []
                images = []
                for event in events[i:i + batch_size]:
                    images.append(Image.open(BytesIO(base64.b64decode(event["png"], validate=True))).convert("RGB"))
                    texts.append(self._chat([{"role": "user", "content": [
                        {"type": "image"}, {"type": "text", "text": EVENT_PROMPT.format(event=event["kind"])},
                    ]}]))
                reports.extend(self._generate(texts, images, self.metadata["event_tokens"]))
            numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(reports, start=1))
            context = [{"role": "user", "content": REVIEW_PROMPT.format(reports=numbered)}]
            review, = self._generate([self._chat(context)], None, self.metadata["review_tokens"])
            context.extend([{"role": "assistant", "content": review}, {"role": "user", "content": AREA_PROMPT}])
            batch = self.processor(text=[self._chat(context)], return_tensors="pt").to("cuda:0")
            # Restrict the final decision to the eight valid one-token labels. An
            # invalid text format must never silently switch to a rule-based policy.
            labels = [self.processor.tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 9)]
            if any(len(ids) != 1 for ids in labels):
                raise ValueError("Expected one tokenizer id per digit")
            logits = self.model(**batch, use_cache=False).logits[0, -1, [ids[0] for ids in labels]]
            probs = logits.float().softmax(dim=0).cpu().tolist()
            return {
                "reports": reports, "review": review, "critical_area": AREAS[int(logits.argmax())],
                "sector_probabilities": dict(zip(AREAS, probs)),
            }


def _digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def serve(queue: Path, model: LocalVLM) -> None:
    server_id = uuid4().hex
    ready = queue / "ready.json"
    try:
        write_json(ready, {"server_id": server_id, **model.metadata})
        while not (queue / "STOP").exists():
            try:
                requests = sorted(queue.glob("request-*.json"), key=lambda p: p.stat().st_mtime_ns)
            except FileNotFoundError:
                # A client cancelled a pending request while the queue was being scanned.
                continue
            if not requests:
                time.sleep(0.1)
                continue
            for request in requests:
                key = request.stem.removeprefix("request-")
                response = {"server_id": server_id, "request_id": key}
                start = time.monotonic()
                try:
                    payload = _read(request)
                    if payload["server_id"] != server_id or payload["request_id"] != key:
                        raise ValueError("Wrong server or request id")
                    response.update(model.analyse(payload["events"]))
                except Exception as error:
                    response["error"] = f"{type(error).__name__}: {error}"
                response["elapsed_seconds"] = time.monotonic() - start
                if request.exists():
                    reply = queue / f"reply-{key}.json"
                    write_json(reply, response)
                    # A cancellation can race the atomic publication of this reply.
                    try:
                        request.unlink()
                    except FileNotFoundError:
                        reply.unlink(missing_ok=True)
    finally:
        ready.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--queue-dir", required=True, type=Path)
    parser.add_argument("--probe", action="store_true", help="Run one synthetic two-event probe and exit")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve(strict=True)
    queue = args.queue_dir.resolve()
    queue.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(queue.iterdir()):
        raise FileExistsError(f"Use a fresh queue directory: {queue}")
    model = LocalVLM(model_dir, queue)
    if args.probe:
        from .curricuvlm import event_png

        events = []
        for y in (0.0, -0.75):
            car = dict(x=30.0, y=y, length=4.6, width=1.8, heading=0.0)
            rows = [{"ego": dict(car, x=10 + i * 0.8, y=0.0), "participants": [car]} for i in range(21)]
            png = event_png(rows, pedestrian=False)
            (queue / f"probe-{len(events)}.png").write_bytes(png)
            events.append({"kind": "collision", "png": base64.b64encode(png).decode("ascii")})
        start = time.monotonic()
        result = model.analyse(events)
        result["elapsed_seconds"] = time.monotonic() - start
        write_json(queue / "probe.json", {**model.metadata, **result})
        print(json.dumps(result), flush=True)
    else:
        serve(queue, model)


if __name__ == "__main__":
    main()
