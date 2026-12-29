"""Frozen, local Qwen3-8B teacher for the byte reader. No gold answer input."""
import argparse
from collections import Counter
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import string
import time


REVISION = "b968826d9c46dd6066d109eabc6255188de91218"  # Required at staging.
PROMPT = ("Use only the passage. Give the shortest complete answer by copying "
          "one exact contiguous span from the passage. Preserve case. "
          "If the passage does not answer the question, output just a single "
          "hyphen (-). Do not add a label, quotes or explanation.")
LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
GIB = 1 << 30
MAX_CONTEXT, MAX_NEW, MAX_WORDS = 1024, 24, 100_000


def milliseconds(start):
    return (time.monotonic_ns() - start) // 1_000_000


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(args):
    # Hash the actual files, not the model's display name or a symlink target.
    files = {p.name: digest(p) for p in sorted(args.model.iterdir())
             if p.is_file() and not p.name.startswith(".")}
    if not any(p.endswith(".safetensors") for p in files):
        raise ValueError("local Qwen3 safetensors weights required")
    packages = {k: version(k) for k in ("torch", "accelerate", "numpy", "transformers",
                                       "tokenizers", "safetensors")}
    if packages["transformers"] != "4.57.3":
        raise ValueError("expected transformers 4.57.3")
    return dict(model="Qwen/Qwen3-8B", required_revision=REVISION, files=files,
                packages=packages, input_sha256=digest(args.input),
                code_sha256=digest(Path(__file__)), batch=args.batch,
                max_context=MAX_CONTEXT, max_new=MAX_NEW, seed=0)


def read_input(path):
    rows, seen = [], set()
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            row = line.rstrip("\n").split("\t")
            if (len(row) != 3 or row[0] in seen or "\x00" in line or
                    any(not x or x != " ".join(x.split()) for x in row)):
                raise ValueError(f"expected unique id, passage and question only at line {i}")
            seen.add(row[0])
            rows.append(row)
    if not rows:
        raise ValueError("empty teaching set")
    return rows


def vocabulary(rows):
    counts = Counter()
    for _, passage, question in rows:
        for field in (passage, question):
            for token in field.split(" "):
                word = token.strip(string.punctuation).translate(LOWER)
                if word and len(word.encode("utf-8")) <= 96:
                    counts[word] += 1
    return sorted(counts, key=lambda w: (-counts[w], w))[:MAX_WORDS]


def extract(passage, text):
    text = " ".join(text.split())
    if len(text) >= 2 and (text[0], text[-1]) in (
            ('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")):
        text = text[1:-1].strip()
    if text == "-":
        return "-"
    if text and text != "!":
        for match in re.finditer(re.escape(text), passage):
            a, b = match.span()
            if a and text[0].isalnum() and passage[a-1].isalnum():
                continue
            if b < len(passage) and text[-1].isalnum() and passage[b].isalnum():
                continue
            return text
    return "!"


def decode(tok, passage, tokens, stop):
    # A row that hits the cap is missing evidence, even when its prefix matches.
    for i, token in enumerate(tokens):
        if token in stop:
            text = tok.decode(tokens[:i], skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)
            return extract(passage, text)
    return "!"


class Teacher:
    def __init__(self, model_dir):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.t = torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with bfloat16 required")
        free, total = torch.cuda.mem_get_info(0)
        if free < 20 * GIB:
            raise RuntimeError("less than 20 GiB free on GPU 0")
        # Leave 1 GiB for allocations outside PyTorch's caching allocator.
        torch.cuda.set_per_process_memory_fraction(19 * GIB / total, 0)
        torch.manual_seed(0)
        opts = dict(local_files_only=True, trust_remote_code=False)
        self.tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left", **opts)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map={"": 0}, use_safetensors=True,
            attn_implementation="sdpa", **opts).eval().requires_grad_(False)
        if self.model.config.model_type != "qwen3" or self.model.config.hidden_size != 4096:
            raise ValueError("expected Qwen3-8B")
        eos = self.model.generation_config.eos_token_id
        self.stop = {eos} if isinstance(eos, int) else set(eos)
        if not self.stop or self.tok.pad_token_id is None:
            raise ValueError("expected pad and stop tokens")

    def answers(self, rows):
        prompts, result = [], ["!"] * len(rows)
        for i, (_, passage, question) in enumerate(rows):
            messages = [{"role": "system", "content": PROMPT},
                        {"role": "user", "content": f"Passage\n{passage}\nQuestion\n{question}"}]
            ids = self.tok.apply_chat_template(messages, tokenize=True,
                                               add_generation_prompt=True, enable_thinking=False)
            if 0 < len(ids) <= MAX_CONTEXT:  # Never silently crop the evidence.
                prompts.append((i, ids))
        if not prompts:
            return result
        data = self.tok.pad([{"input_ids": ids} for _, ids in prompts],
                            padding=True, return_attention_mask=True,
                            return_tensors="pt").to("cuda:0")
        with self.t.inference_mode():
            output = self.model.generate(
                input_ids=data.input_ids, attention_mask=data.attention_mask,
                max_new_tokens=MAX_NEW, logits_to_keep=1, do_sample=False,
                temperature=None, top_p=None, top_k=None, num_beams=1,
                use_cache=True, pad_token_id=self.tok.pad_token_id)
            generated = output[:, data.input_ids.shape[1]:].tolist()
        for (i, _), tokens in zip(prompts, generated, strict=True):
            result[i] = decode(self.tok, rows[i][1], tokens, self.stop)
        return result

    def codes(self, words):
        # FP32 is confined to the teacher. Axis j is floor(j * width / 256).
        import numpy as np
        t = self.t
        weight = self.model.get_input_embeddings().weight
        axes = t.arange(256, device=weight.device) * weight.shape[1] // 256
        vectors = np.empty((len(words), 256), dtype=np.float32)
        with t.inference_mode():
            for start in range(0, len(words), 256):
                strings = [" " + w for w in words[start:start+256]]
                groups = self.tok(strings, add_special_tokens=False).input_ids
                lengths = np.array([len(g) for g in groups], dtype=np.int32)
                if not lengths.all():
                    raise ValueError("empty tokenization")
                ids = t.tensor([k for g in groups for k in g], device=weight.device)
                parts = weight[ids[:, None], axes].float().cpu().numpy()
                sums = np.add.reduceat(parts, lengths.cumsum() - lengths, axis=0)
                vectors[start:start+len(strings)] = sums / lengths[:, None].astype(np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError("nonfinite teacher vector")
        if len(words):
            pivot = np.median(vectors, axis=0)
            for packed in np.packbits(vectors > pivot, axis=1, bitorder="big"):
                yield packed.tobytes().hex()

    def peaks(self):
        return dict(peak_allocated_bytes=self.t.cuda.max_memory_allocated(),
                    peak_reserved_bytes=self.t.cuda.max_memory_reserved())


def atomic_write(path, lines):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.writelines(lines)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def restore(file, summary, rows):
    # The fsynced JSON commits a digest and a prefix length after each batch.
    # Discard any tail from an interrupted append, never a committed row.
    h = hashlib.sha256()
    for i in range(summary["rows"]):
        line = file.readline()
        if not line.endswith(b"\n") or line.decode().rstrip("\n").split("\t")[:-1] != rows[i]:
            raise ValueError("bad committed row")
        h.update(line)
    if h.hexdigest() != summary["answers_sha256"]:
        raise ValueError("changed committed answers")
    file.truncate(file.tell())
    return h


def run(args, factory=Teacher):
    start = time.monotonic_ns()
    rows = read_input(args.input)
    limit = min(args.limit or len(rows), len(rows))
    config = identity(args)
    path, answers, codes = (args.out / name for name in ("teacher.json", "answers.tsv", "codes.tsv"))
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["config"] != config or state["rows"] > limit:
            raise ValueError("different run or a shorter prefix requested")
    elif (answers.exists() and answers.stat().st_size) or codes.exists():
        raise ValueError("refusing to overwrite an untracked output")
    else:
        state = dict(config=config, rows=0, answered=0, abstained=0, unusable=0,
                     cumulative_generation_ms=0,
                     answers_sha256=hashlib.sha256().hexdigest())
    teacher = None

    def save(status):
        state.update(status=status, elapsed_ms=milliseconds(start))
        if teacher:
            state.update(teacher.peaks())
        atomic_write(path, [json.dumps(state, sort_keys=True, indent=2), "\n"])

    with answers.open("r+b" if answers.exists() else "x+b") as f:
        h = restore(f, state, rows)
        state.update(total=len(rows), limit=limit, words=0, generated_rows=0,
                     generation_ms=0, peak_allocated_bytes=0, peak_reserved_bytes=0)
        state.pop("codes_sha256", None)
        save("running")
        codes.unlink(missing_ok=True)
        try:
            teacher = factory(args.model)
            for i in range(state["rows"], limit, args.batch):
                batch = rows[i:min(i + args.batch, limit)]
                before = time.monotonic_ns()
                labels = teacher.answers(batch)
                payload = "".join("\t".join([*row, a]) + "\n"
                                  for row, a in zip(batch, labels, strict=True)).encode()
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
                h.update(payload)
                state["rows"] += len(batch)
                state["abstained"] += labels.count("-")
                state["unusable"] += labels.count("!")
                state["answered"] = state["rows"] - state["abstained"] - state["unusable"]
                state["answers_sha256"] = h.hexdigest()
                state["generated_rows"] += len(batch)
                took = milliseconds(before)
                state["generation_ms"] += took
                state["cumulative_generation_ms"] += took
                save("running")
            words = vocabulary(rows[:limit])
            atomic_write(codes, (w + "\t" + bits + "\n" for w, bits in
                                 zip(words, teacher.codes(words), strict=True)))
            state.update(words=len(words), codes_sha256=digest(codes))
            save("complete")
        except Exception:
            save("error")
            raise
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "teacher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = run(args)
        print(json.dumps({k: v for k, v in state.items() if k != "config"}, sort_keys=True))


if __name__ == "__main__":
    main()
