# MusicLLM

Genre-specialized **instrumental** music generation: four LoRA adapters — one per genre
(rock, hip hop, classical, house) — fine-tuned with DoRA (rank 16) on
[Stable Audio 3 Small](https://huggingface.co/stabilityai/stable-audio-3-small-music) and compared
with the base model. Trained on [JamendoMaxCaps](https://huggingface.co/datasets/amaai-lab/JamendoMaxCaps)
tracks; final project for **CSIT 559 (GenAI)**, Montclair State University, by Ron Arevalo and
Tyler Hill, November 2026.

Powered by Stability AI

## Contents

| Path | What it is |
|---|---|
| `explore_genres.py` | Dataset metadata → `jamendo_metadata.parquet` |
| `download_genres.py`, `download_genres.slurm` | Balanced per-genre MP3 downloads → `genre_tracks/` (Hawk) |
| `split_holdout.py` | Train/held-out artist split → `genre_splits/` |
| `prepare_lora_data.py`, `make_latents.slurm` | 30 s captioned clips → SAME-S latents (Hawk GPU) |
| `train_lora.slurm` | LoRA training → `runs/<genre>/` (Hawk GPU) |
| `checkpoints/` | The four trained adapters (`rock.ckpt` … `house.ckpt`, 43 MB each) |
| `compare_lora.py` | Same-prompt base/LoRA pairs → `lora_comparison/` |
| `lora_comparison_hawk/` | The 24 pre-rendered pairs + `prompts.txt` |
| `generate_eval.py`, `generate_eval.slurm` | Eval-set generation → `eval_gen*/` (Hawk GPU) |
| `eval_features.py`, `eval_features.slurm` | Per-clip features → `eval_feats/` (Hawk GPU) |
| `eval_metrics.py` | Metrics → `eval_results/` |
| `eval_results_hawk/` | The results tables + `manifests/` (tracked copy from Hawk) |
| `eval_plots.py`, `eval_plots/` | The nine result figures (PNG) |
| `website/` | Flask web demo |
| `stable-audio-3/` | Stable Audio 3 code (git submodule, commit `77e0398`) |
| `hawk_container.sh` | Runs a command inside the Hawk container |
| `HAWK_TRAINING_PLAN.md` | Step-by-step of the Hawk run |
| `genres.txt` | `explore_genres.py` printout |
| `requirements.txt`, `NOTICE`, `STABILITY_AI_COMMUNITY_LICENSE.md` | Dependencies and licenses |
| `MusicLLM Genre LoRAs for Stable Audio 3.pptx` | The slides (in the submission zip: next to `code/`) |
| `AGENTS.md` | Working notes for AI agents (repo only, not in the submission zip) |

`checkpoints/` (the four LoRA `.ckpt` files, 43 MB each) and the 24 WAVs in
`lora_comparison_hawk/` are in the submission zip but git-ignored. `jamendo_metadata.parquet`,
`genre_tracks/` and the other large intermediates are not included;
`explore_genres.py` and the `.slurm` scripts regenerate them (see
[Reproducing the experiment](#reproducing-the-experiment-hawk)).

## Pipeline

```text
explore_genres.py ──> jamendo_metadata.parquet  (tags for every track, no audio)
  └─ download_genres.py + .slurm ──> genre_tracks/<genre>/*.mp3           (cluster: N per genre)

split_holdout.py ──> genre_splits/<genre>/    (train/heldout symlinks; whole artists held out)
prepare_lora_data.py ──> <genre>_lora_data/  (30 s WAV clips + .txt captions; called by make_latents.slurm)
make_latents.slurm ──> <genre>_latents/ + heldout_clips/<genre>/   (Hawk GPU: cut clips, pre-encode)
train_lora.slurm ──> runs/<genre>/*.ckpt      (Hawk GPU: LoRA on small-music-base)
stable-audio-3/scripts/train_lora.py ──> LoRA checkpoint (.ckpt)          (cluster GPU)
compare_lora.py ──> lora_comparison/         (same prompts, LoRA off vs on)
generate_eval.py + .slurm ──> eval_gen/<genre>/   (Hawk GPU: LoRA off vs on, every held-out clip)
eval_features.py + .slurm ──> eval_feats/<set>/<genre>/ (Hawk GPU: CLAP, AST, spectra per clip)
eval_metrics.py ──> eval_results/ (CPU: KAD/FAD, CLAP score, genre tags, paired CIs)
eval_plots.py ──> eval_plots/ (PNG figures for the slides)
website/website.py ──> http://127.0.0.1:8000  (web demo: base vs LoRA, same seed)
hawk_container.sh ──> runs Stable Audio steps in the Hawk container
```

## Setup

### Local (macOS or Linux)

Use Python 3.10 (pinned in `stable-audio-3/.python-version`).

```bash
git clone --recurse-submodules https://github.com/rarevalo13/MusicLLM.git && cd MusicLLM   # skip in the zip: stable-audio-3/ is included
python3.10 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
```

`requirements.txt` installs Stable Audio 3 from the `stable-audio-3/` folder (it isn't on PyPI)
plus pandas, pyarrow, matplotlib, wandb and flask. If `stable-audio-3/` is empty — e.g. the
folder was copied without git — fetch it at the pinned commit:

```bash
git clone https://github.com/Stability-AI/stable-audio-3 stable-audio-3
git -C stable-audio-3 checkout 77e0398c26f7d22d801ec1bb036307e8b231f741
```

`stabilityai/stable-audio-3-small-music` is gated: accept its terms on Hugging Face with the account
you logged in with (approval is automatic). The base model `stable-audio-3-small-music-base`, the
SAME-S autoencoder and the dataset are not gated.

Generation runs on Apple Silicon (MPS) or an NVIDIA GPU (CUDA); training the LoRAs needs an NVIDIA
GPU.

### Cluster (Hawk)

Hawk's login and compute nodes run RHEL 7.9 (glibc 2.17), too old for the PyTorch 2.7.1 wheels,
so every Stable Audio step runs inside an Ubuntu 22.04 Singularity sandbox
(`containers/ubuntu-22.04`, gitignored) through `./hawk_container.sh`. The data-download jobs
use the conda env `musicllm` instead (`download_genres.slurm` activates it; override with
`CONDA_ENV=`). The container and venv exist in the project's Hawk account; rebuilding them from
scratch isn't scripted (see "How the container was built" in `HAWK_TRAINING_PLAN.md`), which is
also the step-by-step for the whole training run.

```bash
git clone --recurse-submodules https://github.com/rarevalo13/MusicLLM.git && cd MusicLLM
./hawk_container.sh hf auth login       # accept the gated small-music license on HF first
```

- Partitions are already set in the `.slurm` files: CPU `day-long`, GPU `gpu-day-long`.
  `short`/`gpu-short` are the 2 h partitions for smoke tests, e.g. the training smoke test in
  `HAWK_TRAINING_PLAN.md` step 4.1.
- `jamendo_metadata.parquet` is ignored by git, so run `explore_genres.py` on the cluster or copy
  the file over.

## Demo (web app)

`website/` is a small Flask app: type a prompt, pick a genre LoRA (or the base model), listen and
save the WAV. With a LoRA selected, "Also generate with the base model (same seed)" makes the same
track with the LoRA off, so the two can be compared side by side.

```bash
python website/website.py \
    --lora rock=checkpoints/rock.ckpt --lora hiphop=checkpoints/hiphop.ckpt \
    --lora classical=checkpoints/classical.ckpt --lora house=checkpoints/house.ckpt
```

then open http://127.0.0.1:8000. Alternatively, copy the `.ckpt` files into `website/models/` and
run `python website/website.py` with no `--lora`: it loads every `.ckpt` there, named after the
file.

- Write the prompt in the training-caption style: genre, influences, instruments, mood, tempo —
  e.g. `Instrumental classical with film score influences, featuring orchestra, strings, epic,
  cinematic mood, medium tempo`. Pick a genre LoRA and tick "Also generate with the base model
  (same seed)" to hear both.
- The seed used is shown under each track; type it into the Seed box to replay the same track.
- A prompt the LoRAs handle well: the classical one above. One they struggle with:
  `Instrumental rock with indie influences, featuring electric guitar, melancholic mood, medium tempo`.
- Backup without generating anything: the 24 pre-rendered base/LoRA pairs are in `lora_comparison_hawk/<genre>/`
  (`promptN_base.wav` / `promptN_lora.wav`); the prompts and seeds are in
  `lora_comparison_hawk/prompts.txt`.
- Defaults are what `small-music` is tuned for: 8 steps, CFG scale 1, up to 120 s. The first run
  downloads the model weights (the `small-music` repo is gated: `hf auth login`).

## Reproducing the experiment (Hawk)

From the repo root on Hawk (`~/MusicLLM`), the whole run is:

```bash
./hawk_container.sh python explore_genres.py                        # metadata -> jamendo_metadata.parquet (~6 GB of JSONL)
sbatch download_genres.slurm                                        # rock + hip hop, 3,300 each -> genre_tracks/
sbatch download_genres.slurm --genres rock hiphop classical house   # adds classical + house
./hawk_container.sh python split_holdout.py --tracks genre_tracks --per-genre 300
for g in rock hiphop classical house; do sbatch make_latents.slurm $g; done
for g in rock hiphop classical house; do sbatch train_lora.slurm $g; done   # -> runs/<genre>/epoch=2-step=6000.ckpt
for g in rock hiphop classical house; do
    srun -p gpu-short --gres=gpu:1 -c 4 --mem=16G -t 30 ./hawk_container.sh python compare_lora.py \
        --genre $g --lora runs/$g/epoch=2-step=6000.ckpt --out lora_comparison/$g
done
for g in rock hiphop classical house; do
    sbatch generate_eval.slurm $g                                    # eval_gen: small-music, 8 steps (the deployed setting)
    for s in 4 16 32 50; do sbatch generate_eval.slurm $g --steps $s --out eval_gen_steps$s; done
    sbatch generate_eval.slurm $g --model small-music-base --steps 50 --cfg-scale 7 --out eval_gen_base50
done
for g in rock hiphop classical house; do sbatch eval_features.slurm $g; done
srun -p short -c 4 --mem=16G -t 60 ./hawk_container.sh python eval_metrics.py   # -> eval_results/
./hawk_container.sh python eval_plots.py                                        # -> eval_plots/
```

`HAWK_TRAINING_PLAN.md` has the expected outputs and timings for every step. The generation
settings above are the ones recorded in the shipped manifests (`eval_results_hawk/manifests/`):
steps 4/8/16/32/50 on `small-music` with CFG 1.0, and `eval_gen_base50` = `small-music-base` at
50 steps with CFG 7.0.

## Results

All numbers are from the November 20 evaluation run on Hawk (`eval_results_hawk/`): one base and
one LoRA clip per held-out clip — 4,448 matched pairs across the four genres.

**Distribution distance** — KAD ×100 on CLAP embeddings, `small-music` at 8 steps; lower is closer
to real music (source: `eval_results_hawk/distribution.csv`):

| Genre | Real vs real (floor) | Base | LoRA | Gap closed, CLAP | Gap closed, AST |
|---|---|---|---|---|---|
| Rock | 2.5 | 32.8 | 29.8 | +10% | +41% |
| Hip hop | 1.7 | 41.0 | 43.8 | −7% | −41% |
| Classical | 2.0 | 36.0 | 35.9 | 0% | −5% |
| House | 0.6 | 45.9 | 41.7 | +9% | +20% |

`gap_closed = (base − LoRA)/(base − real)`. The classical changes aren't significant; the rock,
house and hip hop changes are, at 95% confidence (1,000 bootstrap resamples over tracks).

**Clipping:** share of LoRA clips with >1% of samples clipped, at 4 / 8 / 16 steps: rock
0.5% / 11% / 51%, hip hop 0.7% / 17% / 76%, house 1.3% / 20% / 80%, classical 0% / 0.3% / 6.5%.
The base model clips 0.3% or less in every genre at 8 steps. The LoRA also adds 3–5 dB below
100 Hz in rock, hip hop and house.

**Speed** — mean seconds per 30 s clip on an A100, base / LoRA:

| Steps | Base | LoRA |
|---|---|---|
| 4 | 0.32 | 0.52 |
| 8 (default) | 0.58 | 0.97 |
| 16 | 1.10 | 1.85 |
| 32 | 2.10 | 3.65 |
| 50 | 3.20 | 5.50 |

Peak GPU memory: 2.1 GB for a 30 s clip with a LoRA loaded.

**Listening:** the 12 same-seed pairs in `lora_comparison_hawk/` were rated informally — base
preferred 5, LoRA 1, no clear winner 6. Not blind; the team's notes are in "Musical output
notes.pdf", next to the slides in the submission.

**Limitations:** LoRA audio is louder and clips; CLAP-based metrics may favour the base model
(Stable Audio 3's post-training used a CLAP loss); captions are built from noisy free-form tags;
one LoRA configuration, no ablations; the listening test was informal; the data's non-commercial
licenses mean research use only.

**Figures** (`eval_plots/`, made by `eval_plots.py` from `eval_results_hawk/`):

- `1_kad_8steps.png` — KAD bars at the deployed 8 steps, CLAP and AST embeddings
- `2_kad_vs_steps.png` — KAD vs steps per genre and embedding, with the real floor and the
  base-checkpoint run
- `3_clipping_vs_steps.png` — share of clips with >1% of samples clipped
- `4_speed_vs_steps.png` — median seconds per 30 s clip, pooled over genres
- `5_per_clip_metrics.png` — AST P(target genre), CLAP zero-shot P(target genre), CLAP score
- `6_spectrum.png` — long-term average spectra
- `7_confusion_ast.png`, `7b_confusion_clap.png` — 4-genre confusion matrices, row-normalised to %
- `8_cross_genre_kad.png` — KAD of each genre's clips vs every reference genre

## Script reference

### `explore_genres.py`

Downloads the dataset's metadata (no audio) and summarizes it. No options.

- Downloads every `.jsonl` file in the dataset repo (1,171 files, about 6 GB, kept in the
  Hugging Face cache) and keeps the records that have a `musicinfo` field.
- `flatten(r)` turns one record into a row: `id, name, artist, duration, license, vocal, speed,
  genres, instruments, moods`.
- Writes `jamendo_metadata.parquet` (394,198 tracks) and prints the top 40 genres, the top 20
  instruments and the license mix.

```bash
python explore_genres.py > genres.txt     # genres.txt in this repo is that printout
```

### `download_genres.py` + `download_genres.slurm`

Downloads a balanced training set: `--per-genre` tracks for each genre. Meant for the cluster,
because it downloads whole shards (about 0.47 GB each).

- Candidates come from `jamendo_metadata.parquet`: instrumental, `--min-sec` to `--max-sec` long,
  and tagged with exactly one of the requested genres (a track tagged both `rock` and `hiphop` is
  skipped).
- Walks the 2,272 shards in a shuffled order (`--seed`). Shards are sorted by track ID and
  neighbouring IDs often belong to one artist, so shuffling spreads the sample across the catalog.
  Each shard is downloaded to `--scratch`, scanned and deleted; `--workers` shards download in
  parallel.
- Saves `<out>/<genre>/<id>.mp3` until every genre reaches `--per-genre`, keeping at most
  `--max-per-artist` tracks per artist per genre.
- Tracks progress in `<out>/manifest.csv` (one row per saved track: `id, genre, artist, name,
  duration, license, genres, shard`) and `<out>/done_shards.txt`. Re-running the same command
  resumes. MP3s are never rewritten; if you delete one, the next run replaces it with another track.
- `status()` formats the progress text, e.g. `rock 123/1500, hiphop 45/1500`.

```bash
python download_genres.py --genres rock hiphop --per-genre 2 --out genre_tracks_test   # local test, a few shards
sbatch download_genres.slurm --per-genre 10 --out genre_tracks_smoke                   # cluster smoke test
sbatch download_genres.slurm                                                           # rock + hiphop, 3,300 each
sbatch download_genres.slurm --genres rock hiphop classical house                      # adds classical + house
```

Options: `--genres` (required), `--per-genre` (1500), `--out` (`genre_tracks`), `--meta`
(`jamendo_metadata.parquet`), `--min-sec` (60), `--max-sec` (600), `--max-per-artist` (20, `0` = no
cap), `--seed` (0), `--workers` (4), `--scratch` (`$TMPDIR` or `/tmp`).

The `.slurm` job (8 CPUs, 16 GB, 24 h, partition `day-long`) runs `--genres rock hiphop
--per-genre 3300 --out genre_tracks` with one worker per CPU and `$TMPDIR` as scratch. Arguments
after the script name override those defaults. If the job fails or times out, submit the same
command again. The log is `slurm-download-genres-<jobid>.out`. The actual rock + hip hop run
scanned 733 of the 2,272 shards — 344.4 GB through scratch in 52 min 50 s — and kept 16 GB of
MP3s (3,300 rock + 3,300 hip hop).

### `prepare_lora_data.py`

Turns a folder of `<id>.mp3` files into the training format of `train_lora.py`: pairs of
`clip.wav` and `clip.txt` (its caption).

- Looks up each track in `--meta`. Skips tracks without metadata, files that don't decode and audio
  that isn't 44.1 kHz; mono becomes stereo.
- Cuts `--chunk-sec` (30 s) chunks, skipping the first `--skip-intro-sec` (10 s) when the track is
  long enough, dropping near-silent chunks and keeping at most `--max-chunks` per track. Each chunk
  is written as `<id>_00.wav` (16-bit stereo, about 5.3 MB) with its caption in `<id>_00.txt`.
- `caption(r)` builds the caption for one metadata row:
  `<label> with <genre> and <genre> influences, featuring <up to 4 instruments>, <up to 3 moods> mood, <tempo> tempo`.
  Parts without tags are left out, and the genre being trained isn't repeated as an influence.
- `tidy(tags, n)` cleans a tag list: drops `instrumental`, `electroamplified` and `computer`, turns
  joined Jamendo tags into words (`electricguitar` → "electric guitar", `hiphop` → "hip hop",
  `lofi` → "lo-fi") and keeps the first `n`. Tempo tags become "very slow", "slow", "medium",
  "fast" or "very fast".

```bash
python prepare_lora_data.py --audio genre_splits/rock/train --genre-tag rock --out rock_clips   # what make_latents.slurm runs
python prepare_lora_data.py --audio genre_tracks/hiphop --genre-tag hiphop   # "Instrumental hip hop" -> hiphop_lora_data/
```

Example caption: `Instrumental rock with metal influences, energetic, powerful mood, medium tempo`.
Moods come from Jamendo's free-form tags, so some captions contain noise such as "pantera mood".

Options: `--audio` (required), `--meta` (`jamendo_metadata.parquet`), `--genre-tag` (`rock`),
`--label` (`Instrumental <genre>`), `--out` (`<genre-tag>_lora_data`), `--chunk-sec` (30),
`--max-chunks` (4), `--skip-intro-sec` (10).

### Training with `stable-audio-3/scripts/train_lora.py`

This script ships with Stable Audio 3. It trains a LoRA on a base checkpoint from a folder of audio
files with `.txt` captions and needs an NVIDIA GPU (Small uses about 2.5 GB of VRAM). Run it inside
`stable-audio-3/`:

```bash
cd stable-audio-3
uv run python scripts/train_lora.py --model small-music-base --data_dir ../rock_lora_data \
    --rank 16 --adapter_type dora-rows --exclude seconds_total \
    --duration 30 --steps 1000 --save_dir ./lora_rock_test
```

- `--model small-music-base`: the default is `medium-base`.
- `--duration 30`: the default of 380 s pads every 30 s clip to 380 s.
- `--exclude seconds_total`: keeps the LoRA off the duration conditioner (recommended upstream for
  small datasets).
- `--save_dir`: the upstream docs show `--output_dir`, which the script doesn't accept.
- Other defaults: `--steps 10000`, `--lr 1e-4`, `--batch_size 1`, a checkpoint and a demo every 500
  steps, CSV logs under `--save_dir`. Checkpoints are `.ckpt` files that contain only the LoRA weights.
- For large datasets, encode the audio once and train on the latents:
  `uv run python scripts/pre_encode_dataset.py --model same-s --data_dir ../rock_lora_data --output_path ../rock_latents`,
  then pass `--encoded_dir ../rock_latents` instead of `--data_dir`.

### `compare_lora.py`

Generates three built-in prompts for one genre (`--genre rock|hiphop|classical|house`, default `rock`) twice,
with the LoRA off (strength 0) and on (strength 1), using the same seed so the LoRA is the only
difference. The LoRA is trained on `small-music-base` and applied to the post-trained
`small-music`.

```bash
cd stable-audio-3
uv run python ../compare_lora.py --lora lora_rock_test/<checkpoint>.ckpt
```

On Hawk, from the repo root (inside the container):

```bash
./hawk_container.sh python compare_lora.py --genre hiphop --lora runs/hiphop/<checkpoint>.ckpt --out lora_comparison/hiphop
```

Writes `lora_comparison/prompt0_base.wav`, `prompt0_lora.wav` and so on, in the folder you run it
from.

Options: `--lora` (required, `.ckpt` or `.safetensors`), `--genre` (`rock`), `--model`
(`small-music`), `--duration` (30), `--out` (`lora_comparison`).

### `generate_eval.py` + `generate_eval.slurm`

Builds the main evaluation set for one genre: for every held-out clip in
`heldout_clips/<genre>/` (30 s WAV + `.txt` caption, written by `make_latents.slurm`), it
generates one clip with the LoRA off and one with it on, prompted by the clip's own caption
with the same seed. The LoRA is applied to `small-music`, same as `compare_lora.py`.

- Processing order is every track's `_00` clip first, then `_01`, and so on
  (`--rounds N` keeps only chunk indexes below N, `--limit N` the first N clips), so stopping
  at any point leaves base and LoRA covering the same clips.
- Writes `<out>/<genre>/base/<clip>.wav`, `<out>/<genre>/lora/<clip>.wav` and
  `manifest.csv` (one row per file: clip, caption, seed, settings, generation seconds).
- Resumable: existing WAVs are skipped and the manifest is repaired on startup, so submitting
  the same command again finishes the set. A manifest made with different
  `--model/--lora/--steps/--cfg-scale/--duration` is refused — use another `--out`.
- If a LoRA output ever comes back bit-identical to its base output, the run stops with an
  error (`check --lora`).

On Hawk, from the repo root (one job per genre; the `.slurm` picks
`runs/<genre>/*-step=6000.ckpt` unless `LORA=` is set):

```bash
sbatch -p gpu-short -t 20 generate_eval.slurm rock --limit 4 --out eval_gen_smoke   # smoke test
for g in rock hiphop classical house; do
    sbatch generate_eval.slurm $g                                    # eval_gen: small-music, 8 steps
    for s in 4 16 32 50; do sbatch generate_eval.slurm $g --steps $s --out eval_gen_steps$s; done
    sbatch generate_eval.slurm $g --model small-music-base --steps 50 --cfg-scale 7 --out eval_gen_base50
done
```

Options: `--genre` (required), `--lora` (required), `--heldout` (`heldout_clips`),
`--out` (`eval_gen`), `--model` (`small-music`), `--duration` (30), `--steps` (8),
`--cfg-scale` (1.0), `--rounds`, `--limit`.

### `eval_features.py` + `eval_features.slurm`

Extracts the per-clip features the metrics use, for one genre and every generated set. Runs on a
Hawk GPU node: `sbatch eval_features.slurm rock` (one job per genre; the `.slurm` passes
`--workers 6`).

- Inputs: the held-out clips `heldout_clips/<genre>/*.wav` + `.txt` (condition `real`) and each
  generated set — `eval_gen`, `eval_gen_steps4/16/32/50`, `eval_gen_base50` — as
  `<set>/<genre>/{base,lora}/*.wav` with captions from the set's `manifest.csv`. `--sets` picks a
  subset; the folder equal to `--heldout` is `real`.
- Per clip: LAION CLAP audio embedding (mean of three 10 s windows, L2-normalised) and CLAP score
  (cosine with the caption's text embedding); AST AudioSet logits, tag probabilities and pooled
  embedding; long-term average spectrum; RMS level, peak, clipped-sample fraction and side/mid
  ratio.
- Writes `eval_feats/<set name>/<genre>/<condition>.npz` and, once, `eval_feats/clap_text_genres.npz`.
  Existing files are kept (`--force` redoes them). A set that's still generating (fewer WAVs than
  held-out clips) or hasn't started is skipped with a warning, so resubmitting later fills in the
  rest (`--allow-partial` processes an unfinished set anyway).
- First run downloads the CLAP and AST weights from Hugging Face once. It uses
  `laion/larger_clap_music_and_speech`, not `laion/larger_clap_music`: the latter's text tower maps
  every caption to nearly the same embedding (verified broken), and the script stops if the four
  genre-name text embeddings come out near-identical.

Options: `--genre` (required), `--sets`, `--heldout` (`heldout_clips`), `--out` (`eval_feats`),
`--batch` (16), `--workers` (4), `--device` (`cuda` if available, else `cpu`), `--limit`, `--force`, `--allow-partial`.

### `eval_metrics.py`

Computes the evaluation metrics from `eval_feats/` — numpy only, so it runs on a CPU node in
seconds-to-minutes. Reads each genre's held-out clips as the reference and
`genre_splits/<genre>/heldout.csv` for the artist of each held-out track, and writes
`eval_results/`:

- `per_clip.csv` — per clip: CLAP score, AST probabilities of the four genres and the 4-way AST
  prediction, CLAP zero-shot genre probabilities and prediction, KL between the AST tag
  distributions of a generated clip and the held-out clip it was prompted from, level stats.
- `paired.csv` — per metric (CLAP score, AST P(target genre), AST and CLAP zero-shot 4-genre
  accuracy and P(target), KL): real/base/LoRA means and LoRA − base with 95% bootstrap CIs
  resampling tracks, a sign-flip permutation p-value over tracks, and the LoRA win rate.
- `distribution.csv` — KAD (CLAP and AST embeddings, with bootstrap CIs) and FAD (CLAP) against
  the held-out clips. Held-out artists are split into two folds; each fold in turn is the
  reference and the other fold is evaluated as real (the floor) and as the base/LoRA clips
  generated from its captions; the folds are averaged. `gap_closed = (base − lora)/(base − real)`.
  KAD follows kadtk (Gaussian kernel, bandwidth = median pairwise distance of the reference,
  unbiased MMD² × 100) except within-set means skip pairs of clips from the same track; the
  embeddings are per clip, so the values aren't comparable with published frame-level numbers.
- `cross_genre.csv` — KAD of every set/condition/genre against every genre's held-out clips.
- `confusion.csv` — 4-genre prediction counts (AST and CLAP zero-shot).
- `ltas.npz`, `ltas_summary.csv` — long-term average spectra; mean |dB| gap to real over
  50 Hz–16 kHz and the share of energy above 16 kHz.
- `folds.csv` — the artist folds.

On Hawk, from the repo root:

```bash
srun -p short -c 4 --mem=16G -t 60 ./hawk_container.sh python eval_metrics.py
```

It prints a KAD table (real = floor, LoRA − base delta, gap closed) and the paired-metric deltas
with p-values. Copy the results to the Mac to inspect them:
`scp -r hawk:MusicLLM/eval_results ./eval_results_hawk` — the tracked copy in this repo also
includes `manifests/`, which `eval_plots.py` needs.

Options: `--genres`, `--sets`, `--reference` (`heldout_clips`), `--feats` (`eval_feats`),
`--splits` (`genre_splits`), `--out` (`eval_results`), `--boot` (1000), `--perm` (10000),
`--seed` (0).

### `eval_plots.py`

Plots the frozen `eval_results/` tables as PNGs for the slides — it recomputes nothing; every
number comes from the CSVs/NPZ (the only derived values are the plotted percentages, medians and
row-normalised confusion cells). It also reads the `<set>/<genre>/manifest.csv` files for the
generation-speed figure: `--manifests` is the folder holding them (`.` = repo root on Hawk;
`eval_results_hawk/manifests` locally — already in the repo as
`eval_results_hawk/manifests/<set>/<genre>/manifest.csv`).

Local, in the venv from Setup:

```bash
python eval_plots.py --results eval_results_hawk --manifests eval_results_hawk/manifests --out eval_plots
```

On Hawk, from the repo root (matplotlib 3.10.8 is already in the container env):

```bash
./hawk_container.sh python eval_plots.py    # eval_results/ + repo-root manifests → eval_plots/
```

Figures written to `--out` (dpi 200): `1_kad_8steps` (KAD bars at the deployed 8 steps, CLAP and
AST), `2_kad_vs_steps` (KAD vs steps per genre and embedding, with the real floor and the
base-checkpoint run), `3_clipping_vs_steps` (share of clips with >1% of samples clipped),
`4_speed_vs_steps` (median seconds per 30 s clip, pooled over genres), `5_per_clip_metrics`
(AST P(target genre), CLAP zero-shot P(target genre), CLAP score), `6_spectrum` (long-term
average spectra), `7_confusion_ast` and `7b_confusion_clap` (4-genre confusion matrices,
row-normalised to %), `8_cross_genre_kad` (KAD of each genre's clips vs every reference genre).

Options: `--results` (`eval_results`), `--manifests` (`.`), `--out` (`eval_plots`).

### Web demo (`website/`)

A local page for the demo: type a prompt, pick the base model or a genre LoRA, listen and save the
WAV. With a LoRA selected, "Also generate with the base model" makes the same track (same seed and
settings) with the LoRA off, so the two can be compared side by side.

Mac or Linux, in the venv from Setup (`requirements.txt` already includes flask):

```bash
python website/website.py \
    --lora rock=checkpoints/rock.ckpt --lora hiphop=checkpoints/hiphop.ckpt \
    --lora classical=checkpoints/classical.ckpt --lora house=checkpoints/house.ckpt
```

With no `--lora`, the app loads every `.ckpt` in `website/models/` instead, named after the file
(create the folder and copy the checkpoints there to use it).

To add the demo to an existing Stable Audio 3 environment instead, install
`website/REQUIREMENTS.txt`.

Any CUDA machine with uv (not Hawk, which needs the container), inside `stable-audio-3/`:

```bash
uv run --with flask==3.1.3 python ../website/website.py --lora rock=../checkpoints/rock.ckpt
```

Then forward the port from your laptop over SSH, for example `ssh -L 8000:127.0.0.1:8000 <gpu-node>`
(through the login node if needed).

Options: `--lora NAME=PATH` (`.ckpt` or `.safetensors`, repeatable; `NAME` defaults to the file
name), `--host` (`127.0.0.1`), `--port` (8000; on macOS, AirPlay Receiver already uses 5000).

The settings default to what `small-music` is tuned for: 8 steps and CFG scale 1. Duration goes up to
120 s, the longest `small-music` generates. The seed used is shown under each track; type it into
the Seed box to generate the same track again.

## Files and folders

| Path | Contents | Ignored by git |
|---|---|---|
| `jamendo_metadata.parquet` | Output of `explore_genres.py` | yes |
| `genres.txt` | Printout of `explore_genres.py` | no |
| `genre_tracks/` | Downloaded MP3s from `download_genres.py` | yes |
| `*_lora_data/` | Training clips from `prepare_lora_data.py` | yes |
| `genre_splits/` | `split_holdout.py` train/heldout links + CSVs | yes |
| `heldout_clips/`, `*_latents/` | Held-out WAV clips; pre-encoded latents | yes |
| `runs/` | LoRA checkpoints from `train_lora.slurm` | yes |
| `checkpoints/` | The four final LoRA `.ckpt` files | yes — in the submission zip |
| `containers/` | Singularity image for Hawk (`ubuntu-22.04`) | yes |
| `lora_comparison/`, `eval_gen*/`, `*.wav` | Generated audio | yes |
| `lora_comparison_hawk/` | 24 pre-rendered base/LoRA pairs; `prompts.txt` tracked, WAVs ignored | WAVs — in the submission zip |
| `eval_feats/` | `eval_features.py` feature `.npz`s | yes |
| `eval_results_hawk/` | `eval_metrics.py` tables copied from Hawk's `eval_results/`, incl. `manifests/` | no |
| `eval_plots/` | `eval_plots.py` PNG figures | no |
| `slurm-*.out` | SLURM job logs | yes |
| `stable-audio-3/` | Stable Audio 3 code | git submodule |

`stable-audio-3/` is a separate repository pinned to a specific commit (`77e0398`). Clone this
project with `git clone --recurse-submodules`, or run `git submodule update --init --recursive`
in an existing clone.

## Dataset and licenses

- JamendoMaxCaps has about 362k instrumental tracks in 2,272 parquet shards (about 1 TB), with
  metadata in JSONL files. A track's ID is its MP3 file name.
- Each track has its own Creative Commons license, many of them non-commercial, so use the data for
  coursework and research only and cite the dataset. `genre_tracks/manifest.csv` and
  `genre_splits/<genre>/*.csv` record each track's license.
- Don't download the full dataset to a laptop.
- Stable Audio 3 Small is released under the [Stability AI Community License](https://stability.ai/license);
  the full text is in `STABILITY_AI_COMMUNITY_LICENSE.md` and the attribution in `NOTICE`. The four
  LoRA checkpoints in `checkpoints/` are Derivative Works under that license.
- The T5-Gemma text encoder the model downloads from Hugging Face is under the Gemma Terms of Use
  (ai.google.dev/gemma/terms); the adapters contain none of its weights.
- `stable-audio-3/` code is MIT (see its `LICENSE`).
