# Training and evaluating the genre LoRAs on Hawk

This is the step-by-step for the full Hawk run — rock + hip hop went through it first (Nov 18),
then classical + house through the same steps (Nov 19), and the evaluation ran Nov 20. It is also
the way to reproduce the run: one LoRA per genre on ~3,000 JamendoMaxCaps tracks each, plus the
one-time Hugging Face setup. Everything runs on the cluster.
Run every command on Hawk from `~/MusicLLM` unless a step says otherwise.

## At a glance

| Step | What | Runs on | Time |
|---|---|---|---|
| 0 | One-time setup: get the code, Hugging Face login, finish the Python environment, check the GPU | login node | ~15 min |
| 1 | Download 3,300 tracks per genre (two runs) | CPU job (`day-long`) | 53 min for rock + hip hop |
| 2 | Set aside ~300 tracks per genre for evaluation | login node | seconds |
| 3 | Cut 30 s clips and encode them, one job per genre | 4 GPU jobs (`gpu-day-long`) | ~1 h per genre |
| 4.1 | Training smoke test | `gpu-short` | 2 min 53 s |
| 4.2 | Train the four LoRAs, one job per genre | 4 GPU jobs (`gpu-day-long`) | ~58 min per genre |
| 5 | Listen to base vs LoRA, copy the results to your laptop | `gpu-short` + laptop | under a minute per genre |
| 6 | Generate the evaluation set (base vs LoRA on every held-out clip) | 24 GPU jobs (`gpu-day-long`) | — |
| 7 | Compute the evaluation metrics (features per genre, then metrics) | 4 GPU jobs (`gpu-day-long`) + 1 CPU job (`short`) | ~1 h per genre; metrics 1 min 40 s |
| 8 | Plot the results | login node or laptop | — |

The four genres' jobs in steps 3–7 run side by side (one GPU each).

**Disk use in your Hawk home (rock + hip hop; the second download adds classical + house on
top):** MP3s 16 GB, held-out clips ~12 GB, latents ~7.5 GB, checkpoints ~0.5 GB. The training
clips (~60 GB per genre) only exist temporarily during step 3, normally on the GPU node's local
disk; each evaluation set in step 6 (`eval_gen*/`) takes ~44 GB.

**Why it's set up this way**

- Hawk runs RHEL 7.9, whose system C library (glibc 2.17) is too old for PyTorch 2.7.1. Every step
  that uses Stable Audio therefore runs inside an Ubuntu 22.04 container through
  `./hawk_container.sh`. The container (`containers/ubuntu-22.04/`) and its Python environment
  (`stable-audio-3/.venv/`) already exist in your Hawk home; neither is in git.
- The download runs in the conda env `musicllm` (Python 3.10 with huggingface_hub, pandas and
  pyarrow; no torch). To create it: `conda create -n musicllm python=3.10`, then
  `conda activate musicllm && pip install huggingface_hub pandas pyarrow`.
- **Held-out tracks:** 300 tracks per genre, from whole artists, are never trained on. They are the
  real-music reference for the evaluation. That's why the download asks for 3,300 per genre: about
  3,000 are left for training.

## Step 0: one-time setup

### 0.1 Connect

```bash
ssh hawk
cd ~/MusicLLM
```

If `ssh hawk` hangs or times out, check your VPN or campus network connection first.

### 0.2 Get the code

First time:

```bash
git clone --recurse-submodules https://github.com/rarevalo13/MusicLLM.git ~/MusicLLM
cd ~/MusicLLM
```

Later updates:

```bash
git pull && git submodule update --init --recursive
```

### 0.3 Hugging Face

Training needs your Hugging Face account. The base model it trains on, `small-music-base`, loads its
text encoder from the gated `stabilityai/stable-audio-3-small-music` repository, and the comparisons
in step 5 and the evaluation generation in step 6 use `small-music` itself. The SAME-S encoder
(step 3) and the dataset aren't gated.

1. **Check that your account has access.** Log in at huggingface.co and open
   https://huggingface.co/stabilityai/stable-audio-3-small-music. If it says you have been granted
   access, you're done. Otherwise accept the Stability AI Community License form on that page
   (approval is automatic).
2. **Create a token.** Go to https://huggingface.co/settings/tokens, choose "Create new token", type
   **Read**, and name it, say, `hawk`. Copy the `hf_...` string. Don't paste it into any file,
   notebook or chat.
3. **Log in on Hawk:**
   ```bash
   ./hawk_container.sh hf auth login
   ```
   Paste the token when asked (nothing appears as you type). Answer `n` if it asks about adding the
   token as a git credential.
4. **Check:**
   ```bash
   ./hawk_container.sh hf auth whoami      # prints your Hugging Face username
   ```

The token is saved in `~/.cache/huggingface/token` on Hawk, and every command run through
`hawk_container.sh`, including the batch jobs, uses it from then on. To remove it:
`./hawk_container.sh hf auth logout`.

### 0.4 Finish the Python environment

```bash
./hawk_container.sh ~/.local/bin/uv pip install --python stable-audio-3/.venv/bin/python \
    pandas==2.3.3 pyarrow==25.0.1 matplotlib==3.10.8 wandb==0.31.0
```

- `pandas` and `pyarrow`: `prepare_lora_data.py` needs them to read the track metadata.
- `matplotlib` and `wandb`: `train_lora.py` imports them, although Stable Audio 3's own dependencies
  don't include them (the project's `requirements.txt` does).
- If they are already installed, the command just reports that and changes nothing.
- Don't run `uv sync` in `stable-audio-3/` from now on: it removes packages that aren't in its lock
  file. If you ever do, run this command again.

### 0.5 Check the GPU

```bash
srun -p gpu-short --gres=gpu:1 -c 2 --mem=8G -t 10 ./hawk_container.sh \
    python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected output: `2.7.1+cu126 True NVIDIA A100-PCIE-40GB`.

## Step 1: download 3,300 tracks per genre

The download reads the track tags from `jamendo_metadata.parquet` in `~/MusicLLM`. Make it once
with `./hawk_container.sh python explore_genres.py` (it downloads ~6 GB of metadata into the
Hugging Face cache), or copy it over from a laptop that ran `python explore_genres.py`.

Rock and hip hop first, then classical and house with the same command plus the two new genres:

```bash
sbatch download_genres.slurm                                        # rock + hip hop, 3,300 each -> genre_tracks/
sbatch download_genres.slurm --genres rock hiphop classical house   # adds classical + house
tail -f slurm-download-genres-<jobid>.out    # Ctrl-C stops watching, not the job
```

- Each log line is one dataset file: tracks kept, progress per genre, and GB downloaded so far.
  To check progress from the files themselves (works even if the log lags):
  `wc -l < genre_tracks/done_shards.txt; for g in rock hiphop classical house; do echo "$g: $(ls genre_tracks/$g | wc -l)"; done`
- **What actually happened (rock + hip hop, Nov 18):** 733 of the 2,272 dataset shards passed
  through the node's disk — 344.4 GB in 52 min 50 s (~109 MB/s) — giving 3,300 rock (1,125 artists) + 3,300 hip hop (872 artists), 16 GB of MP3s.
  Hip hop filled last.
- For the second run: genres whose quota is already met are skipped, the manifest prevents
  duplicates, and the four-way genre exclusivity keeps rock/hip hop-tagged tracks out; house
  fills last.
- **If the job stops** (the 1-day time limit, a node failure), submit the same command again: it
  picks up where it left off.
- **Done** when the log ends with `Done:` and every genre shows `3300/3300`. Check:
  ```bash
  for g in rock hiphop classical house; do echo "$g: $(ls genre_tracks/$g | wc -l)"; done   # 3300 each
  du -sh genre_tracks
  ```

## Step 2: set aside tracks per genre for evaluation

```bash
./hawk_container.sh python split_holdout.py --tracks genre_tracks --per-genre 300
```

- It picks whole artists at random (fixed seed) until each genre has at least 300 held-out tracks,
  so no artist appears in both sets. It prints the training and held-out counts per genre.
- The actual split: rock 2,995 train / 305 held out, hip hop 2,994 / 306. Rock and hip hop went
  through this on Nov 18, before classical and house were downloaded; running it again after the
  second download keeps their split and creates classical's and house's.
- It creates `genre_splits/<genre>/train/` and `genre_splits/<genre>/heldout/` as folders of links
  to the MP3s in `genre_tracks/`; nothing is moved or copied. `train.csv` and `heldout.csv` list the
  tracks.
- Run it once, before step 3. Don't change the split afterwards: the evaluation only means
  something if the held-out tracks were never trained on.

## Step 3: cut clips and encode them

```bash
for g in rock hiphop classical house; do sbatch make_latents.slurm $g; done
```

Each job:
1. cuts the genre's training tracks into 30 s clips with captions (`prepare_lora_data.py`: up to 4
   per track, skipping the first 10 s), on the GPU node's local disk (or in `~/MusicLLM` if that disk
   has less than 100 GB free);
2. cuts the held-out tracks the same way into `heldout_clips/<genre>/`, kept as WAV for evaluation;
3. encodes the training clips with the SAME-S autoencoder into `<genre>_latents/` (one `.npy` and
   one `.json` per clip, plus `silence.npy`), which is what training reads;
4. checks that every clip was encoded, then deletes the temporary clips.

- **What it did:** about 1 h per genre — cutting ~0.4–0.5 s per track, encoding ~0.22 s per clip.
  Rock produced 11,236 training + 1,126 held-out clips; hip hop 10,836 + 1,139. On the GPU node
  `/tmp` had <100 GB free, so the temporary clips went to `~/MusicLLM` instead (the script's
  fallback) and were deleted afterwards.
- **Done** when the log (`slurm-make-latents-<jobid>.out`) ends with a line like
  `rock: 11236 clips -> 11236 latents in rock_latents/`. Check:
  ```bash
  du -sh rock_latents hiphop_latents                 # about 3.7 GB each
  grep -o '"prompt": "[^"]*"' rock_latents/0000000000.json   # the first clip's caption
  ```
- **If a job fails,** it won't overwrite existing latents. Delete only that genre's latents, e.g.
  `rm -rf rock_latents`, and submit it again.

## Step 4: train

### 4.1 Smoke test

Before the full runs, check that training works on Hawk and measure its speed. This trains on the
rock latents from step 3:

```bash
sbatch -p gpu-short -t 30 train_lora.slurm rock --steps 200 --checkpoint_every 200 --save_dir ../runs/smoke
squeue -u $USER                  # repeat until the job is gone
ls runs/smoke                    # expect epoch=...-step=200.ckpt (about 43 MB, LoRA weights only)
```

- The first run also downloads the text encoder, once.
- `sbatch` prints the job ID. Its log is `slurm-train-lora-<jobid>.out`; the end of the log shows
  any error. (On Nov 18 it took 2 min 53 s.)
- **Write down the training speed** that this command prints:
  ```bash
  tr '\r' '\n' < slurm-train-lora-<jobid>.out | grep -oE '[0-9.]+(it/s|s/it)' | tail -1
  ```
  Step 4.2 runs 6,000 steps, so its duration in hours is 6000 ÷ (it/s) ÷ 3600; if the speed is shown
  in s/it, it's 6000 × (s/it) ÷ 3600. For example, 1.0 it/s means about 1.7 hours.

### 4.2 Full runs

```bash
for g in rock hiphop classical house; do sbatch train_lora.slurm $g; done
```

**Settings** (the defaults in `train_lora.slurm`): base model `small-music-base`, rank 16,
`dora-rows`, `--exclude seconds_total`, 30 s clips, batch size 4, 6,000 steps (about two passes over
~11,000 clips), a checkpoint every 1,000 steps.

**What it did:** about 1.75 it/s (7 clips/s), ~58 min per genre; 10.7M trainable of 578M
parameters. The final checkpoint is `runs/<genre>/epoch=2-step=6000.ckpt` (43 MB).

**Watching it:**
- `ls runs/rock` shows a new checkpoint every 1,000 steps, named like `epoch=2-step=6000.ckpt`
  (43 MB each, LoRA weights only).
- The loss for every step is in `runs/rock/lightning_logs/version_0/metrics.csv`.
- The time it takes follows from the speed you measured in step 4.1.

**If a job stops early,** continue from its last checkpoint for the remaining steps. The step counter
restarts at 0 and the optimizer starts fresh, so use a new folder:
```bash
sbatch train_lora.slurm rock --lora_checkpoint ../runs/rock/epoch=1-step=4000.ckpt \
    --steps 2000 --save_dir ../runs/rock_resume
```

**Other settings:** append any `train_lora.py` option, e.g. `--steps 8000`, or for the rank ablation
`--rank 32 --save_dir ../runs/rock_r32`. Use a new `--save_dir` for every run so checkpoints don't
mix. A run longer than a day needs `sbatch -p gpu-week-long -t 3-00:00:00 train_lora.slurm ...`.

## Step 5: listen and copy to the laptop

**On Hawk,** generate three prompts per genre with the LoRA off and on, using the same seed (under
a minute per genre). Use `ls runs/rock` for the exact checkpoint name:

```bash
for g in rock hiphop classical house; do
    srun -p gpu-short --gres=gpu:1 -c 4 --mem=16G -t 30 ./hawk_container.sh python compare_lora.py \
        --genre $g --lora runs/$g/epoch=2-step=6000.ckpt --out lora_comparison/$g
done
```

Each writes `prompt0_base.wav`, `prompt0_lora.wav` and so on.

**On your laptop,** from the repo folder, copy the comparisons and all four checkpoints, then try
the LoRAs in the web demo:

```bash
cd <your MusicLLM checkout>
mkdir -p checkpoints
scp -r hawk:MusicLLM/lora_comparison ./lora_comparison_hawk
for g in rock hiphop classical house; do
    scp "hawk:MusicLLM/runs/$g/epoch=2-step=6000.ckpt" "checkpoints/$g.ckpt"
done
source .venv/bin/activate          # the venv from the README's Setup section
python website/website.py --lora rock=checkpoints/rock.ckpt --lora hiphop=checkpoints/hiphop.ckpt \
    --lora classical=checkpoints/classical.ckpt --lora house=checkpoints/house.ckpt
```

Then open http://127.0.0.1:8000. Checkpoints and WAV files are ignored by git.

## Step 6: generate the evaluation set

This makes the main evaluation set: for every held-out clip in `heldout_clips/<genre>/`, one
clip with the LoRA off and one with it on, from the clip's own caption with the same seed.

**Smoke test first** (a few minutes on `gpu-short`):

```bash
sbatch -p gpu-short -t 20 generate_eval.slurm rock --limit 4 --out eval_gen_smoke
```

When it finishes, check the log (`slurm-generate-eval-<jobid>.out`): the per-clip lines show the
seconds each generation took, and `eval_gen_smoke/rock/` should hold `manifest.csv` (8 rows) and 4
WAVs in each of `base/` and `lora/`. Then delete it: `rm -rf eval_gen_smoke`.

**Full run** — the deployed setting plus the step sweep and the base-checkpoint run, one job per
genre per set, all side by side:

```bash
for g in rock hiphop classical house; do
    sbatch generate_eval.slurm $g                                              # eval_gen: small-music, 8 steps
    for s in 4 16 32 50; do sbatch generate_eval.slurm $g --steps $s --out eval_gen_steps$s; done
    sbatch generate_eval.slurm $g --model small-music-base --steps 50 --cfg-scale 7 --out eval_gen_base50
done
```

Each job uses that genre's `runs/<genre>/*-step=6000.ckpt` automatically (set `LORA=<path>` to
override); `eval_gen_base50` applies it to `small-music-base` instead of `small-music`. **Watching it:**
`tail -f slurm-generate-eval-<jobid>.out` shows one line per clip, and
`ls eval_gen/rock/lora | wc -l` vs `ls heldout_clips/rock/*.wav | wc -l` shows the progress
(numbers should match when done). **If a job stops,** submit the same command again: existing
WAVs are skipped and it picks up where it left off. **Done** when the log ends with
`complete: every held-out clip has both files`.

**What it produced (Nov 20):** held-out clips rock 1,126, hip hop 1,139, classical 1,050, house
1,133 — 4,448 matched base/LoRA pairs; 44 GB per set. Mean seconds per 30 s clip, base/LoRA: 4
steps 0.32/0.52, 8 steps 0.58/0.97, 16 1.1/1.85, 32 2.1/3.65, 50 3.2/5.5; `small-music-base` 50
steps CFG 7: 3.45/5.8. Peak VRAM 2.1 GB. Leave the WAVs on Hawk; the evaluation runs there too.

## Step 7: compute the evaluation metrics

Two stages: extract per-clip features on a GPU (one job per genre), then compute the metrics on a
CPU node.

```bash
for g in rock hiphop classical house; do sbatch eval_features.slurm $g; done
```

Each features job reads the held-out clips and every finished generated set (`eval_gen`,
`eval_gen_steps4/16/32/50`, `eval_gen_base50`) and writes `eval_feats/<set>/<genre>/` — CLAP and
AST embeddings and scores, AudioSet tag probabilities, spectra and level stats per clip. A set
that's still generating is skipped with a warning; resubmit the same command once the
generate-eval jobs are done (existing feature files are kept, so it only does what's missing).
Log: `slurm-eval-features-<jobid>.out`. The first run downloads the CLAP and AST weights once.
Each job took about an hour; the four ran on one GPU node.

Then the metrics — 1 min 40 s on a CPU node:

```bash
srun -p short -c 4 --mem=16G -t 60 ./hawk_container.sh python eval_metrics.py
```

It writes `eval_results/` (`per_clip.csv`, `paired.csv`, `distribution.csv`, `cross_genre.csv`,
`confusion.csv`, `ltas.npz`, `ltas_summary.csv`, `folds.csv`) and prints a summary: KAD of the
real floor, base and LoRA against the held-out clips with the share of the base-to-real gap the
LoRA closes, plus paired per-clip metrics with confidence intervals. Copy it to the Mac (small),
plus the manifests `eval_plots.py` needs in step 8:

```bash
# on the Mac:
scp -r hawk:MusicLLM/eval_results ./eval_results_hawk
for s in eval_gen eval_gen_steps4 eval_gen_steps16 eval_gen_steps32 eval_gen_steps50 eval_gen_base50; do
    for g in rock hiphop classical house; do
        mkdir -p "eval_results_hawk/manifests/$s/$g"
        scp -q "hawk:MusicLLM/$s/$g/manifest.csv" "eval_results_hawk/manifests/$s/$g/manifest.csv"
    done
done
```

## Step 8: plots

```bash
# on Hawk, from the repo root:
./hawk_container.sh python eval_plots.py     # eval_results/ + repo-root manifests -> eval_plots/
# or on the laptop, with the results copied over in step 7:
python eval_plots.py --results eval_results_hawk --manifests eval_results_hawk/manifests --out eval_plots
```

Writes the nine PNG figures to `eval_plots/`.

## Clean up (optional)

- Keep `genre_tracks/`, `genre_splits/`, `heldout_clips/`, the `*_latents/` folders, `runs/` and
  the `eval_gen*/` sets until the project is graded: the evaluation and any retraining need them.
  The `eval_gen*/` sets are ~44 GB each; delete them once `eval_results/` and `eval_feats/` are no
  longer needed.
- `make_latents.slurm` deletes its own temporary clips. If a job was killed, remove any leftover
  `<genre>_clips_<jobid>/` folder from the repo.

## Not done

- The blind A/B listening test with 10–15 classmates.
- The ablations (rank 8/32, smaller training sets) — the flags are in step 4.2's "Other settings".

## Reference

### Partitions

| Partition | Nodes | Time limit |
|---|---|---|
| `short` (default) | CPU | 2 h |
| `day-long`, `week-long` | CPU | 1 day, 7 days |
| `gpu-short` | A100 | 2 h |
| `gpu-day-long`, `gpu-week-long` | A100 | 1 day, 7 days |

The `.slurm` files choose their partition; `sbatch -p <partition> -t <time> ...` overrides it.

### Job commands

```bash
squeue -u $USER                                        # your queued and running jobs
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS   # how a finished job went
scancel <jobid>                                        # stop a job
tail -f slurm-<name>-<jobid>.out                       # follow a job's log
```

### Troubleshooting

| Symptom | Fix |
|---|---|
| `ssh hawk` hangs or times out | Check your VPN or campus network connection |
| `git pull` asks for a GitHub password or says "Permission denied (publickey)" | The repo is public, so switch to its HTTPS address: `git remote set-url origin https://github.com/rarevalo13/MusicLLM.git`, then pull again |
| `gated repo`, `401` or "Please log in" | Step 0.3 |
| `No module named 'pandas'` (or `pyarrow`, `matplotlib`, `wandb`) | Step 0.4 |
| CUDA not available, or "Found no NVIDIA driver" | The command didn't get a GPU: use a `gpu-*` partition with `--gres=gpu:1` (the `.slurm` files do) |
| `make_latents.slurm`: "already has files" | Delete that genre's `<genre>_latents/` and resubmit |
| Download job stopped | Submit it again; it resumes |

### What's where (in `~/MusicLLM` on Hawk)

| Path | Contents |
|---|---|
| `containers/ubuntu-22.04/` | The container |
| `stable-audio-3/.venv/` | Python environment (PyTorch 2.7.1 for CUDA 12.6) |
| `genre_tracks/` | Downloaded MP3s and `manifest.csv` |
| `genre_splits/` | Training and held-out track lists (links) |
| `heldout_clips/<genre>/` | Held-out 30 s clips for evaluation |
| `<genre>_latents/` | Encoded training clips |
| `runs/<genre>/` | Checkpoints and training logs |
| `lora_comparison/` | Base vs LoRA comparison WAVs |
| `eval_gen/<genre>/` | Evaluation set: `base/` + `lora/` WAVs and `manifest.csv` |
| `eval_feats/<set>/<genre>/` | Per-clip feature `.npz`s (CLAP, AST, spectra, levels) |
| `eval_results/` | Metric tables from `eval_metrics.py` |
| `eval_plots/` | PNG figures from `eval_plots.py` |
| `~/.cache/huggingface/` | Downloaded models and your Hugging Face token |

### How the container was built

Hawk's Singularity 3.5.3 can't pull current Docker images, so the container is a sandbox (a plain
directory) made from Ubuntu's official 22.04 base image, with CA certificates added. The Python
environment was installed with `uv sync --extra lora` in `stable-audio-3/`, plus the packages in
step 0.4. Singularity's `--nv` option alone didn't make the NVIDIA driver visible in this image, so
`hawk_container.sh` also binds the driver libraries into it.
