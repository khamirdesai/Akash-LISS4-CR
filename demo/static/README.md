# Static demo

Source of the [demo Space](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Demo).

`precompute.py` imports the Gradio app in [`../space`](../space) (models, metric code and the delivered scene runtime)
and writes every image and score the page can show, for every combination of its switches, to `replay/`.
`index.template.html` is the page; the build fills `__DATA__` with `replay/data.json` and `__HOW__` with
`../space/how.html`, and copies `replay/bench`, `replay/scenes`, the input windows and `../space/fonts` beside it.
On a laptop CPU the precompute takes about five minutes.
