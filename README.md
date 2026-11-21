# MusicLLM

A genre-specialized **instrumental** music generator, built for CSIT 559 (GenAI) at Montclair State.
We LoRA fine-tune [Stable Audio 3 Small](https://huggingface.co/stabilityai/stable-audio-3-small-music)
on rock and hip hop tracks from [JamendoMaxCaps](https://huggingface.co/datasets/amaai-lab/JamendoMaxCaps)
and compare the fine-tuned model with the original.

## Pipeline

```text
explore_genres.py ──> jamendo_metadata.parquet  (tags for every track, no audio)
  ├─ select_tracks.py ──> selected_ids.txt ─┬─ download_sample.py         (Mac: a few MP3s)
  │                                         └─ extract_audio.py + .slurm  (cluster: every shard)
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

| Script | Purpose | Runs on |
|---|---|---|
| `explore_genres.py` | Download the dataset metadata and print genre counts | Mac or cluster |
| `select_tracks.py` | List the track IDs for one or more genres | Mac |
| `download_sample.py` | Stream a few MP3s for local tests | Mac |
| `download_genres.py` + `.slurm` | Download a balanced number of tracks per genre | Cluster |
| `extract_audio.py` + `.slurm` | Extract every selected track, one shard at a time | Cluster |
| `split_holdout.py` | Split each genre's MP3s into train/held-out artist links | Mac or cluster |
| `prepare_lora_data.py` | Cut MP3s into captioned 30 s training clips | Mac or cluster |
| `make_latents.slurm` | Cut training clips and pre-encode latents on a Hawk GPU | Hawk GPU |
| `train_lora.slurm` | LoRA training on `<genre>_latents/` → `runs/<genre>/` | Hawk GPU |
| `hawk_container.sh` | Run a command inside the Ubuntu container on Hawk | Hawk |
| `compare_lora.py` | Generate the same prompts with the LoRA off and on | Cluster GPU |
| `generate_eval.py` + `.slurm` | Generate LoRA off/on clips for every held-out clip | Hawk GPU |
| `eval_features.py` + `.slurm` | Extract CLAP/AST/spectrum features per held-out and generated clip | Hawk GPU |
| `eval_metrics.py` | Compute KAD/FAD, CLAP score and genre-tag metrics from the features | Hawk CPU |
| `eval_plots.py` | Plot `eval_results/` + manifests as PNG figures | Mac or cluster |
| `stable_audio_test.py` | One-off text-to-music test | Mac |
| `website/website.py` | Web demo: prompt in, WAV out; base model and LoRA side by side | Mac or cluster GPU |

## Setup

### Local (macOS)

Use Python 3.10 (pinned in `stable-audio-3/.python-version`).

```bash
git submodule update --init --recursive        # fetches stable-audio-3/
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./stable-audio-3      # Stable Audio 3 (+ torch, soundfile, huggingface_hub)
python -m pip install datasets pandas pyarrow  # used by the data scripts
hf auth login
```

If the environment in `stable-audio-3/.venv310-clean` already exists, activate it instead:
`source stable-audio-3/.venv310-clean/bin/activate`.

`stabilityai/stable-audio-3-small-music` is gated: accept its terms on Hugging Face with the account
you logged in with (approval is automatic). The base model `stable-audio-3-small-music-base`, the
SAME-S autoencoder and the dataset are not gated.

### Cluster (Hawk)

Hawk's login and compute nodes run RHEL 7.9 (glibc 2.17), too old for the PyTorch 2.7.1 wheels,
so every Stable Audio step runs inside an Ubuntu 22.04 Singularity sandbox
(`containers/ubuntu-22.04`, gitignored) through `./hawk_container.sh`. The data-download jobs
use the conda env `musicllm` instead (`download_genres.slurm` activates it; override with
`CONDA_ENV=`). The container and venv exist in the project's Hawk account; rebuilding them from
scratch isn't scripted (see "How the container was built" in `HAWK_TRAINING_PLAN.md`), which is
also the step-by-step for the whole training run.

```bash
git clone --recurse-submodules git@github.com:rarevalo13/MusicLLM.git && cd MusicLLM
./hawk_container.sh hf auth login       # accept the gated small-music license on HF first
```

- Partitions are already set in the `.slurm` files: CPU `day-long`, GPU `gpu-day-long`.
  `short`/`gpu-short` are the 2 h partitions for smoke tests, e.g. the training smoke test in
  `HAWK_TRAINING_PLAN.md` step 1.
- `jamendo_metadata.parquet` and `sample_tracks/` are ignored by git, so copy them to the cluster
  yourself.

## Quick start (local)

```bash
python stable_audio_test.py                               # generate 30 s of music -> neo_soul.wav
python explore_genres.py                                  # ~6 GB of metadata -> jamendo_metadata.parquet
python select_tracks.py --genres rock                     # -> selected_ids.txt
python download_sample.py --n 30 --ids selected_ids.txt   # -> sample_tracks/*.mp3
python prepare_lora_data.py --audio sample_tracks --out rock_lora_data
```

Then train on the cluster (see [Training](#training-with-stable-audio-3scriptstrain_lorapy)).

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

### `select_tracks.py`

Lists the track IDs for one or more genres. Reads `jamendo_metadata.parquet` from the current folder.

- Keeps instrumental tracks tagged with any of `--genres` (case-insensitive) that last between
  `--min-sec` and `--max-sec`.
- Writes `selected_ids.txt` (one ID per line) and `selected_metadata.csv`, replacing earlier ones,
  and prints the track count, total hours and license mix.

```bash
python select_tracks.py --genres rock                          # 27,289 tracks (the current selected_ids.txt)
python select_tracks.py --genres hiphop --min-sec 60 --limit 500
```

Options: `--genres` (required), `--min-sec` (30), `--max-sec` (600), `--limit` (random sample of
this size, seed 0).

### `download_sample.py`

Streams the dataset and saves the first `--n` matching tracks as MP3s without downloading whole
shards to disk. Use it for small local samples.

- With `--ids`, only tracks listed in that file are saved. Tracks arrive in dataset order, so a
  rare genre takes longer to find.
- MP3s already in `--out` count toward `--n` and are never rewritten. The stream position is saved
  in `<out>/stream_state.pkl`, so the next run continues where the last one stopped.
- `save_state()` writes `stream_state.pkl` after every saved track and every 500 rows scanned.
  `write_ids()` writes all saved IDs to `<out>/downloaded_ids.txt`.

```bash
python download_sample.py --n 30 --ids selected_ids.txt   # 30 rock tracks -> sample_tracks/
python download_sample.py --n 40 --ids selected_ids.txt   # adds 10 more, resuming the stream
python download_sample.py --n 5 --out any_tracks          # first 5 tracks of any genre
```

Options: `--n` (100), `--ids` (none: any track), `--out` (`sample_tracks`), `--restart` (scan from
the first row again; existing files are still skipped). Use a new `--out` or `--restart` when you
change `--ids`, because the saved position belongs to the old filter.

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
sbatch download_genres.slurm                                                           # full run: rock + hiphop, 3,300 each
```

Options: `--genres` (required), `--per-genre` (1500), `--out` (`genre_tracks`), `--meta`
(`jamendo_metadata.parquet`), `--min-sec` (60), `--max-sec` (600), `--max-per-artist` (20, `0` = no
cap), `--seed` (0), `--workers` (4), `--scratch` (`$TMPDIR` or `/tmp`).

The `.slurm` job (8 CPUs, 16 GB, 24 h, partition `day-long`) runs `--genres rock hiphop
--per-genre 3300 --out genre_tracks` with one worker per CPU and `$TMPDIR` as scratch. Arguments
after the script name override those defaults. If the job fails or times out, submit the same
command again. The log is `slurm-download-genres-<jobid>.out`. Rough estimate for the full run:
~640–700 shards (~300–330 GB) pass through scratch and about 17 GB of MP3s are kept.

### `extract_audio.py` + `extract_audio.slurm`

Extracts the tracks listed in an ID file (default `selected_ids.txt`), one shard per call. Covering
a whole selection means reading all 2,272 shards (about 1 TB), so do that on the cluster.

- `--list` prints the number of shards.
- `--shard-index i` downloads shard `i` (in file name order) to `<scratch>/jmc_shard_<i>`, writes
  `<out>/<id>.mp3` for every listed ID it contains, then deletes the shard. Re-running a shard
  rewrites the same files, so retries are safe.

```bash
python extract_audio.py --list                              # 2272
python extract_audio.py --shard-index 0 --out audio_subset  # one shard, ~0.5 GB download
sbatch --array=0-567%20 extract_audio.slurm --out /persistent/path/audio_subset
```

Options: `--list`, `--shard-index`, `--ids` (`selected_ids.txt`), `--out` (`audio_subset`),
`--scratch` (`$TMPDIR` or `/tmp`).

The `.slurm` job array gives each task 4 shards (`PER_TASK`) because SLURM arrays are often capped
at 1,001 tasks: `--array=0-567` covers all 2,272 shards and `%20` runs at most 20 tasks at once.
Arguments after the script name go to `extract_audio.py`. Retry failed tasks with
`sbatch --array=<task ids> extract_audio.slurm <same arguments>`.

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
python prepare_lora_data.py --audio sample_tracks --out rock_lora_data       # 29 tracks -> up to 116 clips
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
sbatch generate_eval.slurm rock     # then one per genre: hiphop classical house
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
`scp -r hawk:MusicLLM/eval_results ./eval_results_hawk`.

Options: `--genres`, `--sets`, `--reference` (`heldout_clips`), `--feats` (`eval_feats`),
`--splits` (`genre_splits`), `--out` (`eval_results`), `--boot` (1000), `--perm` (10000),
`--seed` (0).

### `eval_plots.py`

Plots the frozen `eval_results/` tables as PNGs for the slides — it recomputes nothing; every
number comes from the CSVs/NPZ (the only derived values are the plotted percentages, medians and
row-normalised confusion cells). It also reads the `<set>/<genre>/manifest.csv` files for the
generation-speed figure: `--manifests` is the folder holding them (`.` = repo root on Hawk;
`eval_results_hawk/manifests` locally after copying them over).

Local, with the results copied from Hawk:

```bash
stable-audio-3/.venv310-clean/bin/python eval_plots.py \
    --results eval_results_hawk --manifests eval_results_hawk/manifests --out eval_plots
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

### `stable_audio_test.py`

Generates 30 s with `small-music` from the prompt written in the script and saves `neo_soul.wav`.
Edit the prompt and file name in the script.

```bash
python stable_audio_test.py
```

The first run downloads the model weights. Warnings that Flash Attention is disabled are harmless.
With `small-music`, keep `cfg_scale` at 1: other values change the output and slow generation down,
even though the upstream docs say it has no effect. Raising `steps` above the default 8 doesn't
necessarily help (the script uses 50 steps and CFG 5). Without a script:
`stable-audio --model small-music -p "lo-fi hip hop beat, 90 BPM" --duration 30 -o beat.wav`.

### Web demo (`website/`)

A local page for the demo: type a prompt, pick the base model or a genre LoRA, listen and save the
WAV. With a LoRA selected, "Also generate with the base model" makes the same track (same seed and
settings) with the LoRA off, so the two can be compared side by side.

Mac, in the Stable Audio 3 environment:

```bash
source stable-audio-3/.venv310-clean/bin/activate
pip install -r website/REQUIREMENTS.txt
python website/website.py                                   # open http://127.0.0.1:8000
python website/website.py --lora rock=path/to/rock.ckpt --lora hiphop=path/to/hiphop.ckpt
```

Cluster GPU node, inside `stable-audio-3/`:

```bash
uv run --with flask==3.1.3 python ../website/website.py --lora rock=lora_rock_test/<checkpoint>.ckpt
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
| `selected_ids.txt`, `selected_metadata.csv` | `select_tracks.py --genres rock` (27,289 tracks) | no |
| `sample_tracks/` | 29 rock MP3s from `download_sample.py` | yes |
| `genre_tracks*/`, `*_tracks/`, `audio_subset/` | Downloaded MP3s | yes |
| `*_lora_data/` | Training clips from `prepare_lora_data.py` | yes |
| `genre_splits/` | `split_holdout.py` train/heldout links + CSVs | yes |
| `heldout_clips/`, `*_latents/` | Held-out WAV clips; pre-encoded latents | yes |
| `runs/` | LoRA checkpoints from `train_lora.slurm` | yes |
| `containers/` | Singularity image for Hawk (`ubuntu-22.04`) | yes |
| `lora_comparison/`, `eval_gen*/`, `*.wav` | Generated audio | yes |
| `eval_feats/` | `eval_features.py` feature `.npz`s | yes |
| `eval_results/` | `eval_metrics.py` metric tables | no |
| `eval_plots/` | `eval_plots.py` PNG figures | no |
| `slurm-*.out` | SLURM job logs | yes |
| `stable-audio-3/` | Stable Audio 3 code | git submodule |

`stable-audio-3/` is a separate repository pinned to a specific commit. Clone this project with
`git clone --recurse-submodules`, or run `git submodule update --init --recursive` in an existing
clone.

## Dataset and licenses

- JamendoMaxCaps has about 362k instrumental tracks in 2,272 parquet shards (about 1 TB), with
  metadata in JSONL files. A track's ID is its MP3 file name.
- Each track has its own Creative Commons license, many of them non-commercial, so use the data for
  coursework and research only and cite the dataset. `selected_metadata.csv` and `manifest.csv`
  record each track's license.
- Don't download the full dataset to a laptop.
- Stable Audio 3 is released under the [Stability AI Community License](https://stability.ai/license).
