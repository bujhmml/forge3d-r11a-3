# Image to Three.js miner

Generates a Three.js module for a prompt image through the competition witness: drafts, selection, rewrites against
renders and a final pick, within the per-prompt budget. Every module is centered on the origin and scaled uniformly to
fit the unit cube.

The code also has a last step that can tilt the finished model, on in every plan (`tilt=Tilt()` in
`miner404/versions.py`). When the photo shows the object from above and the model is low (no taller than 0.7 of
its width), the model is tilted about the X axis toward the height the photo was taken from, at most 22 degrees.
The height comes from the outline of the photo and one render of the untilted model. Tilting changes only the pose in the
unit cube: the shape, parts and materials stay the same, and the model is centered and scaled uniformly afterwards. The
judge looks at the model from fixed cameras, and the tilt brings those views closer to the photo. The numbers of this rule
(share of the height, limits, how low a model must be) were chosen by verdicts of a local copy of the round judge on
pictures of past rounds.

Two of the rewrite steps (the third and the fifth) also tell the writer what to fix first: where each key part sits,
then its size, and what not to break. The order in that list was chosen and checked by verdicts of a local copy of the
round judge on changed models. The prompt also keeps standing box-like objects square to the axes instead of turning
them by 45 degrees, because the judge's fixed cameras already show their corner.

Every rewrite is also checked for a turn of the whole object about the vertical axis. The rewritten model and its parent
are rendered once from straight above, and the main axis of each outline is found. When the outline is clearly longer
than wide and the rewrite turned it at least 10 degrees away from the X and Z axes (and 8 degrees further than the
parent), the rewrite is dropped before the step check, the parent stays, and the next rewrite is told the turn was
dropped. This keeps the pose the prompt asks for (a long object runs along X, a standing object keeps its axes square)
even when a writer copies the photo's three-quarter view by turning the whole model. The check looks only at turns about
the vertical axis made by the rewrites; the tilt about the X axis comes later, in the last step.

Output caps on calls are set a little above the longest replies seen so far. The budget reserves less for each call that
way, so the last edit steps fit within the per-prompt limits more often.

A full rewrite at the max reasoning effort takes 10 to 15 minutes, and the provider closes a call after about 15
minutes; the witness then records the call as failed, and a failed call counts neither toward the credits nor toward the
calls of the image. When that happens the pipeline sends the same rewrite once more (at most once per image) and
otherwise sends the same request to gpt-6.1-sol at xhigh effort, the fallback the step already uses when its credits do
not cover the max-effort call. A max-effort rewrite that fails with a provider error gets one more try after a short wait
and then the same fallback; a max-effort repair of a module that failed to render falls back the same way. If the
fallback fails too, the step keeps the current module and the chain goes on. Each choice follows only the recorded
outcome of a call, never a clock, so a replay of the recorded calls takes the same path.

The witness refuses a call to a model that is missing from its price table before the call reaches the provider, and
records it as failed; such a call counts neither toward the credits nor toward the calls of the image. Each check on
gpt-6.2-sol therefore has a spare, the same check on gpt-6.1-sol. If the witness still records a check on gpt-6.2-sol
as failed after the waits any call gets, the spare check decides that step, and from the next step on the image follows
the same plan with gpt-6.1-sol in place of gpt-6.2-sol (`_older` in `miner404/versions.py`): gpt-6.1-sol writes the
remaining full rewrites at max effort, without the line about the turn of the object, and runs every check. This switch,
too, follows only the recorded outcome of a call.

This build is planned for 3,000,000 credits and 60 calls per image.
The plan follows `credits_per_prompt` and `calls_per_prompt` in `miner404/pricing.json`: `g62f5` below 4 million credits,
`g62f2` from 4 million credits. Both have two rewrites for colors and materials, then full rewrites that gpt-6.2-sol
writes at max effort, with one more line asking it to keep the whole object turned as in the current model, then small
edits while the credits last; gpt-6.2-sol also runs the check after every step from the first full rewrite on. The draft,
the color and material rewrites, the small edits and the repairs of modules that failed to render stay on gpt-6.1-sol.
`g62f5` has four full rewrites and up to eight small edits, `g62f2` five full rewrites and up to six small edits. A rewrite
starts only when the credits left also cover the check that follows it, and a lower call limit drops the last steps.
Below 5 million credits the budget reserves the full output cap of every call, to keep the image within the limit. A
check reserves its input as three images of 1,300 tokens each plus its text, above the input of every check recorded so
far, and an output cap of 2,048 tokens. The number of full rewrites and small edits was chosen on pictures of past rounds
by verdicts of a local copy of the round judge.

Entry point: `main.py` -> `async generate(image, seed, witness) -> str | None`. The plan is `ACTIVE_PLAN` in
`miner404/versions.py`.

## Live run

```sh
uv venv --python 3.13 .venv-live
uv pip install --python .venv-live/bin/python -r requirements.txt
git clone --branch miner-runtime-v0.1.5 --depth 1 https://github.com/404-Repo/404-gen-subnet.git ../404-sdk
```

Create `witness.json` next to `main.py`, with `witness_url` set to `https://witness.subnet404.xyz` and
`proof_parameters` set to the absolute path of `404-sdk/witness-server/verifier/params`. Then:

```sh
.venv-live/bin/python main.py --prompts prompts.txt --seed PUBLISHED_SEED --wallet-name NAME --wallet-hotkey HOTKEY
```

## Credits

The pipeline is a fork of [TiltGilt/VertexLoom](https://github.com/TiltGilt/VertexLoom) at 2385ec1, itself built on
taohunter251/lark-ridge, SmoothTight/newvictor, Rabbit692/sedge-hollow and research-somthing-t/lumen-kit.

A budget reserve setting is adapted from the public round-5 submissions taohunter251/knot-stack and
bottleneck-earbud/plover-gate.

The step plan, the stronger step gate, the detail and dark-color lines, the stretch fix and `miner404/powfix.py` follow
the public round-7 submission Olauge-Secret/whimbrel-carr-dub at a64d02a, itself a fork of this pipeline.

The pose line that keeps a long thin object on the diagonal shown in the photo follows the public round-7 submission
bottleneck-earbud/treecreeper-crag-hope at c186dae.

Retrying preview renders on gateway timeouts (HTTP 502 and 504) and rendering a slow multi-view preview one view at
a time follow the public round-7 and round-8 submissions of every523Thing (for example lantern27 and rowan64).

Tilting the finished model to match the photo follows the public submission TiltGilt/MeshHarbor; the camera fit is
written for this repository.

`miner404/patch.py` and the SEARCH/REPLACE edit format come from kaito0311/3d-gen-sub (MIT License, see `NOTICE.md`).
