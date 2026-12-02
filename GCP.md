# Running CrossWatch on a GCP GPU VM (edited from VS Code)

You edit in VS Code on your laptop, and the code, data and GPU live on a Compute Engine VM.
VS Code **Remote-SSH** (already installed) opens the VM's folder as if it were local, so the terminal,
Python interpreter and debugger all run on the VM.

Fill these in once and paste them into your terminal:

```bash
PROJECT=<your-project-id>        # the GCP project that has the credits
ZONE=us-central1-a               # any zone with L4/T4 GPUs; change it if creation fails for lack of capacity
VM=crosswatch
```

## 1. Install the gcloud CLI and log in (laptop, once)

`gcloud` isn't on your PATH right now (an old `~/.config/gcloud` exists, but the CLI isn't installed).

```bash
brew install --cask google-cloud-sdk
gcloud auth login
gcloud config set project $PROJECT
gcloud config set compute/zone $ZONE
```

## 2. Check that the project will spend the credits (console, once)

1. **Billing**: Console → Billing → *My projects*. `$PROJECT` must be linked to the billing account that holds the
   credits (Billing → *Credits* shows the remaining balance). Or run: `gcloud billing projects describe $PROJECT`.
2. **APIs**: `gcloud services enable compute.googleapis.com`
3. **GPU quota**: new projects usually have **0 GPUs**. IAM & Admin → Quotas → search `GPUs (all regions)`
   → request 1. Also check the per-region quota for your GPU (e.g. `NVIDIA L4 GPUs` in `us-central1`).
   Approval takes minutes to a day.
4. **Budget alert** (recommended): Billing → Budgets & alerts → set it at your credit amount.

## 3. Create the VM

A single **L4 (24 GB)** fits this project well: DINOv2 ViT-S extraction plus small GRU/Transformer/PCPA training.
`g2-standard-8` includes one L4. Use a Deep Learning VM image so the NVIDIA driver comes preinstalled.

```bash
# pick a current PyTorch/CUDA image family (names change over time):
gcloud compute images list --project deeplearning-platform-release \
  --filter="family~'common-cu|pytorch'" --format="value(family)" | sort -u

gcloud compute instances create $VM \
  --machine-type=g2-standard-8 \
  --image-project=deeplearning-platform-release --image-family=<family-from-above> \
  --boot-disk-size=250GB --boot-disk-type=pd-balanced \
  --maintenance-policy=TERMINATE \
  --metadata=install-nvidia-driver=True
```

- **Disk**: 250 GB covers the ~74 GB of clips, caches, venv and runs.
- **Cheaper**: add `--provisioning-model=SPOT` (about 60–70% off, but the VM can be stopped at any time. Fine for
  feature extraction because it resumes. Save checkpoints when training.)
- **T4 instead** (cheaper, slower): `--machine-type=n1-standard-8 --accelerator=type=nvidia-tesla-t4,count=1`.

### 3b. When creation fails with "not enough resources" (stockout)

That error means the zone is out of capacity. It is not a quota problem. `scripts/gcp_create_vm.sh` runs the same
create command, but loops over every US zone that offers an L4 and then every US zone that offers a T4. It writes the
zone it lands in back to `.env` and to your gcloud config:

```bash
bash scripts/gcp_create_vm.sh --dry-run            # show the zone order and commands
bash scripts/gcp_create_vm.sh                      # on-demand, one sweep over all zones
bash scripts/gcp_create_vm.sh --mode spot --loop   # Spot, re-sweep every 2 min until one sticks
bash scripts/gcp_create_vm.sh --mode flex          # DWS Flex-start (below)
```

**DWS Flex-start** (`--mode flex`) creates the VM with `--provisioning-model=FLEX_START`. Instead of failing right
away, the request waits in a zone's queue for up to `--wait` (2h max). The VM sits in `PENDING` status and starts within
about 2 minutes of capacity freeing up. The price is discounted from on-demand, and the VM isn't reclaimed at random like Spot (it is stopped for host maintenance, though).
It runs for at most `--run` (7d max) and is then **stopped**, not deleted, so the disk is kept.
The script watches each zone for the full wait and then moves on to the next zone.

- **No queue position or ETA.** GCP only reports `PENDING` until the VM runs. The script prints how long it has been
  waiting. From another terminal: `gcloud compute instances describe $VM --zone <zone> --format='value(status)'`.
- **Cancel** a queued request by deleting the pending VM: `gcloud compute instances delete $VM --zone <zone>`.
- **Restarting** after a stop (yours or the 7-day limit) does *not* queue. It fails immediately if the zone is full.
  So during a crunch, leave the VM running and use the full 7 days.
- Flex-start uses your **preemptible** GPU quota, the same as Spot (this project has 1 L4 and 1 T4 per region).

## 4. Connect VS Code to the VM

```bash
gcloud compute ssh $VM          # first time: creates your SSH key and sets up the driver; type `exit` after
gcloud compute config-ssh       # writes ~/.ssh/config entries, host = crosswatch.<zone>.<project>
```

In VS Code: `Cmd+Shift+P` → **Remote-SSH: Connect to Host…** → choose `crosswatch.<zone>.<project>`.
After it connects, install the **Python** and **Jupyter** extensions *on the remote* (VS Code offers this).

> The external IP changes each time you stop and start the VM. Re-run `gcloud compute config-ssh` after every start.

## 5. Get the code onto the VM (private GitHub repo)

`crosswatch/` becomes its own private GitHub repo. The course repo already ignores `final_project/crosswatch`,
so the two repos don't interfere. Only code goes in: `.gitignore` already excludes `data/`, `runs*/`,
`third_party/` and `.venv/` (the VM rebuilds or downloads all of those).

**5a. Create the repo (laptop, once).** `gh` is already installed and logged in.

```bash
cd ~/columbia/coms-4995-dl-for-cv/final_project/crosswatch
git init -b main
git add .
git status                        # check: no data/, runs/, .venv/ or third_party/ in the list;
                                  # uv.lock, pyproject.toml and .python-version MUST be in it
git commit -m "Initial commit: CrossWatch (PyTorch)"
gh repo create crosswatch --private --source=. --push
```

**5b. Let the VM use GitHub (on the VM, once).** Open a terminal through `gcloud compute ssh $VM`
or the VS Code remote terminal:

```bash
type -p gh >/dev/null || (curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
  | sudo dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg \
  && echo "deb [signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
  | sudo tee /etc/apt/sources.list.d/github-cli.list >/dev/null \
  && sudo apt-get update -qq && sudo apt-get install -y gh)
gh auth login                     # GitHub.com → HTTPS → "Login with a web browser", then paste the code shown
gh auth setup-git                 # git push/pull now use that login
git config --global user.name  "<your name>"
git config --global user.email "<your GitHub email or noreply address>"
```

**5c. Clone it on the VM:**

```bash
cd ~ && gh repo clone crosswatch  # → ~/crosswatch
```

**Daily workflow.** Open `~/crosswatch` on the VM through Remote-SSH, edit there, then commit and push from the VS Code
Source Control panel or the terminal (`git add -A && git commit -m "..." && git push`).
Treat the **VM as the main working copy**. If you also edit on the laptop, always `git pull` before you start
and `git push` when you finish, on both machines, so neither copy falls behind. If a pull changed `uv.lock`,
run `uv sync` (or just use `uv run`, which syncs automatically).
If you delete the VM, everything you pushed is safe on GitHub. Anything you didn't push is lost, along with `runs/`
(see step 8).

## 6. Set up the environment on the VM (once)

The environment is managed by **uv**: the Python version comes from `.python-version` (uv downloads it, so the
image's system Python doesn't matter) and the packages from `uv.lock`, so the VM gets exactly the versions you
locked on the laptop. In the VS Code remote terminal:

```bash
cd ~/crosswatch
bash scripts/gcp_bootstrap.sh     # apt tools, uv, `uv sync --locked` (.venv with PyTorch + CUDA), setup.sh, GPU check
exec $SHELL -l                    # reload the shell so `uv` (in ~/.local/bin) is on PATH
```

Then choose the interpreter: `Cmd+Shift+P` → *Python: Select Interpreter* → `~/crosswatch/.venv/bin/python`.
TensorFlow is never installed. `reference/` stays as a record only.

**Changing dependencies.** Use `uv add <pkg>` / `uv remove <pkg>` (never `pip install`). That updates
`pyproject.toml` and `uv.lock`; commit both, and on the other machine run `uv sync` after `git pull`.
If `uv sync --locked` fails with "lockfile needs to be updated", someone edited `pyproject.toml` without
re-locking: run `uv lock` on the laptop, commit, pull.

## 7. Run jobs (always inside tmux)

If VS Code disconnects or your laptop sleeps, any job started in a plain terminal is killed. Use tmux:

```bash
tmux new -s cw                    # later, to reattach: tmux attach -t cw   (detach: Ctrl-b then d)
cd ~/crosswatch
uv run scripts/smoke_test.py      # check everything works first
bash scripts/download_clips.sh    # download on the VM: datacenter bandwidth, nothing to upload
uv run scripts/extract_crops.py
uv run scripts/extract_dinov2.py
uv run scripts/train_pcpa.py 2>&1 | tee runs/pcpa.log
uv run scripts/train.py --model gru --name dinov2_gru --seeds 0,1,2 2>&1 | tee runs/gru.log
...
```

`uv run` uses `.venv` without activating it (and re-syncs it first if the lock changed). If you prefer plain
`python ...`, run `source .venv/bin/activate` once per tmux window.

Watch the GPU with `watch -n2 nvidia-smi`.

## 8. Get results back and stop paying

```bash
# from the laptop
rsync -avz crosswatch.$ZONE.$PROJECT:~/crosswatch/runs/ ~/columbia/coms-4995-dl-for-cv/final_project/crosswatch/runs/

gcloud compute instances stop $VM     # no GPU/CPU charges while stopped; the disk still costs about $25/month for 250 GB
gcloud compute instances start $VM    # then: gcloud compute config-ssh
gcloud compute instances delete $VM   # when the project is done (deletes the disk too)
```

A running VM costs money even when idle. **Stop it when you aren't using it.**
