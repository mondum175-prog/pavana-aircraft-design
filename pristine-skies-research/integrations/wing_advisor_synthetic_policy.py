"""Request a fixed search rule using an entirely invented, constant prompt."""

import argparse
from hashlib import sha256
from http.client import HTTPConnection, HTTPSConnection
import json
from pathlib import Path


STRATEGIES = ("lowest-prediction", "near-incumbent", "diverse")
LOCAL_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
HOSTED_MODEL = "nvidia/nemotron-3-ultra-550b"
HOSTED_IDS = {HOSTED_MODEL, "nvidia/nemotron-3-ultra-550b-a55b"}
MESSAGES = (
    {"role": "system", "content": "Select one fixed policy for an invented computational engineering benchmark. "
     "Return one JSON object with only the string field strategy. Choose an exact strategy ID from the list."},
    {"role": "user", "content": "In an invented transonic wing-design study, the objective is verified improvements "
     "per native solver hour. Verification criteria are strict and fixed. The solver chooses what actually passes. "
     "A weakly informative local fit predicts the response from completed runs; earlier predictions broadly match "
     "the solver but can miss strong designs. Changing the shape slightly near a measured best design is cheap to "
     "propose, while diverse designs probe gaps in the evidence. Every proposed shape must respect the same "
     "bounds and undergo identical native checks. Choose ONE strategy to use repeatedly with a limited solver "
     "budget: lowest-prediction (lowest fitted drag proxy), near-incumbent (smallest normalized geometry distance "
     "to the best measured design), or diverse (largest minimum normalized distance from measured designs)."},
)
PROMPT_SHA256 = sha256(json.dumps(MESSAGES, sort_keys=True).encode()).hexdigest()
EXERCISES = (
    MESSAGES,
    (MESSAGES[0], {"role": "user", "content": "Imagine a public toy aerodynamic design exercise. "
     "An optimizer repeatedly proposes almost identical profile shapes near a plateau. Its drag predictions "
     "are imperfect, and the simulator must independently verify lift, pitching moment, and drag. Choose one "
     "next proposal rule under the same solver budget: lowest-prediction, near-incumbent, or diverse."}),
    (MESSAGES[0], {"role": "user", "content": "Consider a synthetic test of two CFD solvers. "
     "A cheap solver ranks candidate profiles, while a more expensive solver checks matched flight conditions. "
     "A suspected ranking bias might depend on the shape family. Choose one repeatable candidate-priority rule "
     "to sample under equal native verification budgets: lowest-prediction, near-incumbent, or diverse."}),
)
EXERCISE_HASHES = tuple(sha256(json.dumps(case, sort_keys=True).encode()).hexdigest() for case in EXERCISES)


def request_verified_strategy(model, *, exercise=0, timeout=90):
    # The only selectable remote inputs are this module's invented, versioned prompts.
    if type(exercise) is not int or not 0 <= exercise < len(EXERCISES):
        raise ValueError("Unknown synthetic advisor exercise")
    body = {"messages": EXERCISES[exercise], "model": model, "stream": False}
    if model == LOCAL_MODEL:
        conn = HTTPConnection("127.0.0.1", 11434, timeout=timeout)
        body.update(think=False, options={"temperature": .1, "seed": 71, "num_predict": 160})
        endpoint = "/api/chat"
    else:
        if model != HOSTED_MODEL:
            raise ValueError("Unknown model for the synthetic policy experiment")
        conn = HTTPSConnection("blockrun.ai", timeout=timeout)
        body.update(temperature=.1, max_tokens=8192, chat_template_kwargs={"enable_thinking": False})
        endpoint = "/api/v1/chat/completions"
    try:
        conn.request("POST", endpoint, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read(131073)
        if len(raw) > 131072 or response.status != 200:
            raise ValueError(f"Invalid model response, HTTP {response.status}")
        result = json.loads(raw)
        if type(result) is not dict:
            raise ValueError("The advisor response was not a JSON object")
        if model == LOCAL_MODEL:
            if result.get("model") != model or not result.get("done") or result.get("done_reason") == "length":
                raise ValueError("Ollama did not complete a Qwen response")
            output = result["message"]["content"]
        else:
            if any(response.getheader(name, "").strip().lower() in {"1", "true"}
                   for name in ("X-Fallback-Used", "X-Health-Reroute")):
                raise ValueError("Free host routed the request to a fallback")
            if (result.get("model") not in HOSTED_IDS
                    or response.getheader("X-Served-Model", result.get("model")) not in HOSTED_IDS):
                raise ValueError("Free host did not confirm the requested Ultra model")
            if response.getheader("X-Free-Model", "").strip().lower() != "true":
                raise ValueError("Free host did not confirm free-tier execution")
            choice = result["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError(f"Hosted Ultra did not complete a response ({choice['finish_reason']})")
            output = choice["message"]["content"]
        choice = json.loads(output)
        if type(choice) is not dict or set(choice) != {"strategy"} or choice["strategy"] not in STRATEGIES:
            raise ValueError("Expected exactly one supported search strategy")
        policy = {"schema": "pavana-fixed-wing-advisor-v1", "model_tag": model,
                  "strategy": choice["strategy"], "synthetic_prompt_sha256": EXERCISE_HASHES[exercise]}
        return policy, {"served_model": result["model"], "response_sha256": sha256(raw).hexdigest()}
    finally:
        conn.close()


def request_strategy(model, *, exercise=0, timeout=90):
    policy, _ = request_verified_strategy(model, exercise=exercise, timeout=timeout)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("ultra", "qwen"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The policy already exists. Give a new output path for a separate experiment.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy = request_strategy(HOSTED_MODEL if args.model == "ultra" else LOCAL_MODEL)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(policy, stream, indent=2)
        stream.write("\n")
    print(f"{args.model}: {policy['strategy']}")


if __name__ == "__main__":
    main()
