"""Convert released clinical preference pairs to the Halo training format."""
import json
import sys

def need(ok, message):
    if not ok:
        raise ValueError(message)

def clean(messages):
    out = []
    for m in messages:
        need(
            m["role"] in ("system", "user", "assistant")
            and m["content"]
            and "<|" not in m["content"],
            "unsafe message",
        )
        out.append({k: m[k] for k in ("role", "content")})
    return out

def pair_row(r):
    need(
        r["same_prompt"]
        and (not r["eligible"] or r["rewards"][0] > r["rewards"][1])
        and r["chosen_index"] == 0,
        "invalid pair",
    )
    need(
        r["loss_masks"]
        == [[int(m["role"] == "assistant") for m in c] for c in r["completions"]],
        "action mask",
    )
    return dict(
        prompt=clean(r["prompt"]),
        completions=list(map(clean, r["completions"])),
        rewards=r["rewards"],
        weight=r["curriculum_weight"],
    )

if __name__ == "__main__":
    pool = [json.loads(line) for line in sys.stdin]
    chosen = [pool[json.loads(line)["pool_index"]] for line in open(sys.argv[1])]
    need(len(chosen) == 640, "pair count")
    for row in chosen:
        print(json.dumps(pair_row(row)))
