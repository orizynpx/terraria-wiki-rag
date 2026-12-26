# Running on Kaggle Notebooks (contingency)

The single notebook `notebooks/terraria_rag_colab.ipynb` is environment-aware:
on Kaggle it clones the repo to `/kaggle/working/terraria-wiki-rag`, reads inputs
from `/kaggle/input`, and writes artifacts/runs under `/kaggle/working`.

## 1. Create Kaggle input datasets

Create private datasets for:

1. **ZIM dataset** — upload
   `terraria.wiki.gg_en_all_full_2026-10.zim` into a dataset, e.g.
   `terraria-zim`. The notebook searches `/kaggle/input` recursively for the
   filename.
2. **Optional cached artifacts dataset** — upload the contents of the Drive
   `data/processed/` folder as a dataset, e.g. `terraria-rag-artifacts`:
   ```text
   chunks.parquet
   aliases.parquet
   parse_manifest.json
   chunk_vectors.npy
   embedding_progress.json
   lancedb.tar.gz
   index_manifest.json
   ```
   The notebook auto-detects the directory containing `parse_manifest.json` +
   `chunks.parquet` + `aliases.parquet` and reuses it, avoiding reparse and
   re-embedding. Without this dataset, the notebook parses the ZIM and embeds
   from scratch.

## 2. Configure the Kaggle notebook

- **Accelerator:** GPU (T4 x2 or similar; the pipeline uses one device).
- **Internet:** On (needed for Git clone, pip installs, and Hugging Face model
  downloads). Kaggle may require phone verification to enable internet.
- **Secrets:** Add `GEMINI_API_KEY` and optionally `GEMINI_API_KEY_1` through
  `GEMINI_API_KEY_5` (separate Google Cloud projects, for quota rotation) under
  **Add-ons → Secrets**. `GOOGLE_API_KEY` is still accepted as a fallback. The
  Ragas cell checks `kaggle_secrets.UserSecretsClient` in addition to Colab
  secrets and environment variables. Judge model is chosen with `JUDGE_MODEL`
  in the notebook config cell.

## 3. Run

1. Open `notebooks/terraria_rag_colab.ipynb` in a Kaggle notebook with the
   datasets above attached.
2. Run the cells top-to-bottom.
   - Cell 1 selects the CUDA-compatible prebuilt `llama-cpp-python` wheel
     automatically (`cu130` for CUDA 13, `cu125` for CUDA 12.5+, otherwise
     `cu124`) in the generation cell.
   - Cell 2/3 reuse the attached parse artifacts when present.
   - `RAGAS_LIMIT = 5` keeps the Ragas check quota-safe; set to `None` for the
     full run.
   - The next cell optionally scores `answer_accuracy` as a supplementary
     metric using separate `ragas_extra_rows.jsonl` / `ragas_extra_scores.csv`
     files. It does not touch or recompute the baseline four metrics. Set
     `RAGAS_EXTRA_LIMIT = 5` for a smoke test, then `None` for all 35 rows.
   - To add the supplementary metric to an existing run, stay in the same
     kernel (do not rerun the config cell, which creates a new `RUN_ID`) and
     run only the supplementary Ragas cell.
   - `RUN_INTERACTIVE_CHAT = False` by default; set `True` and run the final
     chat cell for independent Q&A.
   - `CHAT_MODE = "gradio"` (default) launches a Gradio UI with `share=True`,
     printing a public `*.gradio.live` link; open it while the cell is running.
     Internet must be On. Set `CHAT_MODE = "text"` for the console loop, or
     `GRADIO_SHARE = False` to disable the public link.
3. Outputs are written to:
   ```text
   /kaggle/working/terraria-wiki-rag/data/processed/
   /kaggle/working/terraria-wiki-rag/runs/<run_id>/
   /kaggle/working/models/
   ```
   Download or re-upload as a Kaggle Dataset if you need the artifacts in a
   future session.

## Notes

- `/kaggle/working` is session-local; treat it like `/content` on Colab.
- If Kaggle has no GPU or internet, the bootstrap and parse/reuse cells still
  work, but embedding/generation will be slow or unable to download models.
