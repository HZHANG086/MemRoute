# Local playground

The playground reruns the repository's retrieval and decision policies on editable synthetic messages. A deterministic English grammar reads the selected evidence. This is a local demonstration with no language model or remote inference endpoint.

## Run

With the project Python environment active, run these commands from the root. The model fetch is needed only if the two ONNX models are absent.

~~~sh
python tools/fetch_models.py
python -m memroute.demo
~~~

Open [the local playground](http://127.0.0.1:8765/). The server accepts only the loopback address printed in the terminal. Use Ctrl+C to stop it. Passing `--port 0` selects a free port.

By default the first policy uses [the query-only reward tree](../results/stress/query_only.json) from the robustness experiment. This avoids depending on history-length and project-mention counts. To try the original neural router instead, run `python -m memroute.demo --router results/reference/router.json`.

For a lexical version without neural assets, train a matching router first with the dependencies from the project environment.

~~~sh
python -m memroute run --mode lexical --tokenizer regex_proxy --out runs/demo-lexical
python -m memroute.demo --mode lexical --router runs/demo-lexical/router.json
~~~

## Reading a comparison

The playground shows the original records on the left and the two decisions on the right. Solid lines connect answers to the messages they cite. Enable **Show uncited inputs** to add dotted lines for other records the reader could see. On smaller screens the two answers sit above the history. Select any visible ID to locate the record.

Click the question to edit it and press Enter to compare. Choose **Edit history** to change the conversation or add current context. The editor keeps changes in the current tab only. Opening the saved report or reloading the page starts a fresh playground.

The other navigation tabs open the recorded evaluation at **/report** when the bundled report is available. The [offline report](../results/report.html) also opens directly on disk. Each square represents a test episode. Click a square to inspect the exact trace, or select a method name in the table to see its episode map. Select column headers to change sort order. Inspect failures compares the selected method with the full history.

## Try the examples

1. **Owner withdrawn**. A lexical match to Dana can survive in the flat search. The versioned view keeps e007, a withdrawal. Its citation distinguishes a known deletion from an unobserved fact.
2. **Late correction**. A guest update and a delayed event arrive after the new venue. Ask “As of day 9, where do we meet for project Jade Point?” to compare past and current views.
3. **Temporary visit**. Switch from “Where do I live for project Pearl Bay?” to “Which city am I visiting for project Pearl Bay?” to query two distinct memory attributes.

Try entering “Who is the owner?” without naming a project. For an inline update, select the first example and enter “Day 60 · User: For project Rose Park, the owner is Iris.” under **Edit history → Current context**. A trained router can answer from the current turn alone.

The timeline always depicts the versioned view of the historical records. It is independent of which comparison method is selected. The current turn is an extra input to the reader. Record IDs follow input order. Consult the [grammar and replay notes](memory.md) for supported patterns. No reference labels are assigned to edited inputs.

Use only synthetic test content. The service accepts up to 32 single-line historical messages of 240 characters each. Context has the same limit and questions allow 180 characters. There is no disk-backed inference cache or request log. Parsed records and embeddings may remain in process memory until exit.

## Optional browser checks

With the playground running on its default port and the reference report in place, run the UI checks from another shell. A separate Python environment can hold the optional Playwright dependency. Chrome runs headlessly in a fresh local context.

~~~sh
python -m pip install playwright
python -m tools.check_ui --chrome --widths 320 375 768 961 1440
~~~

For Playwright Chromium, install the browser with `python -m playwright install chromium` and omit `--chrome`. To check the standalone file alone, pass `--only report`. The script checks the archived results, including all 180 episodes and eight failures of the original learned router.
