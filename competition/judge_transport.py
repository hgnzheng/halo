"""The same token prompts, scoring options and seed for an assigned server or local vLLM."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


def payload(model, ids, params):
    body = dict(model=model, prompt=ids, add_special_tokens=False,
                max_tokens=params.max_tokens, seed=params.seed, temperature=params.temperature,
                top_p=params.top_p, return_token_ids=True, skip_special_tokens=params.skip_special_tokens)
    if params.stop_token_ids:
        body["stop_token_ids"] = list(params.stop_token_ids)
    if params.allowed_token_ids:
        letters = list(params.allowed_token_ids)
        body.update(allowed_token_ids=letters, logprobs=len(letters),
                    logprob_token_ids=letters, return_tokens_as_token_ids=True)
    if params.prompt_logprobs is not None:
        body["prompt_logprobs"] = params.prompt_logprobs
    return body


def decode_choice(ids, params, choice):
    if choice["prompt_token_ids"] != ids:
        raise ValueError("server changed prompt token IDs")
    out = NS(text=choice["text"], token_ids=choice["token_ids"],
             finish_reason=choice["finish_reason"], logprobs=None)
    prompt_lp = None
    if params.allowed_token_ids:
        (top,) = choice["logprobs"]["top_logprobs"]
        out.logprobs = [{t: NS(logprob=top["token_id:" + str(t)]) for t in params.allowed_token_ids}]
    if params.prompt_logprobs is not None:
        raw = choice["prompt_logprobs"]
        prompt_lp = [None if row is None else {int(t): NS(logprob=x["logprob"]) for t,x in row.items()}
                     for row in raw]
    return NS(prompt_token_ids=ids, outputs=[out], prompt_logprobs=prompt_lp)


class Server:
    def __init__(self, url, model):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
            raise ValueError("expected an HTTP server root or /v1 URL")
        self.root = url.rstrip("/")
        if not self.root.endswith("/v1"):
            self.root += "/v1"
        self.model = os.environ.get("VLLM_MODEL_NAME") or model

    def complete(self, pair):
        prompt, params = pair
        ids = prompt["prompt_token_ids"]
        body = payload(self.model, ids, params)
        request = Request(self.root + "/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(request, timeout=300) as response:
            (choice,) = json.load(response)["choices"]
        return decode_choice(ids, params, choice)

    def generate(self, prompts, params, use_tqdm=False):
        with ThreadPoolExecutor(max_workers=24) as pool:
            return list(pool.map(self.complete, zip(prompts, params, strict=True)))


def engine(settings):
    url = os.getenv("VLLM_SERVER_URL")
    if url:
        return Server(url, settings["model"])
    from vllm import LLM
    return LLM(**settings)
