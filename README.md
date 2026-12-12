# PDC Assignment 2: Food-101 multi-GPU training, serving and Jenkins retraining

**Student:** FA23-BCS-054 · **Course:** CSC334 Parallel and Distributed Computing (BCS-7, Fall 2026)

The project fine-tunes an ImageNet-pretrained **ResNet-50** on Food-101 (101 classes). Training runs on a Kaggle notebook with **GPU T4 x2**, using PyTorch **DistributedDataParallel**. The model is served by a **FastAPI** app in Docker on a cloud VM. A **Jenkins** Freestyle job retrains and redeploys the model automatically whenever a new data batch is pushed to `data/`.

## Repository layout

| Path | What it is |
|---|---|
| `config/FA23-BCS-054.json` | personal config (seed and split fractions) |
| `split.py` | the instructor's split script (Appendix A, unchanged) |
| `train.txt`, `test.txt` | my 70 % / 20 % split as image IDs; the images stay on Kaggle |
| `data/` | data batches (`batch_XX.csv`, columns `image_id,label`); a push here triggers Jenkins |
| `kaggle/train.py` | training script that runs on Kaggle (first run, retrain, or 1-vs-2-GPU benchmark) |
| `kaggle/kernel-metadata.json` | Kaggle notebook settings: GPU, internet, the three dataset sources, T4 x2 |
| `app/` | FastAPI service with `GET /accuracy` and `POST /predict` |
| `Dockerfile` | CPU inference image; packages `model/model.pt` and `model/metrics.json` |
| `jenkins/build.sh` | the Jenkins "Execute shell" build step (batch, then Kaggle, then gate, then deploy) |
| `tools/` | setup and helper scripts (Kaggle bootstrap, manual runs, first deploy, VM setup, smoke test) |
| `report/` | report template and architecture diagram |

## How it works

### Training (`kaggle/train.py`)

The script reads Food-101 from the attached Kaggle dataset `dansbecker/food-101`. It rebuilds the personal split with the same `split()` function as `split.py` and seed `162448688`, which gives 70,700 training and 20,200 test images. It picks its mode automatically:

- **First run** (the checkpoint dataset has no `model.pt`): starts from ImageNet weights, uses 1 warm-up epoch followed by a cosine schedule, and trains for 15–20 epochs. The exact number is chosen after epoch 1 so the run takes about 55 minutes.
- **Retrain** (a `model.pt` exists): loads it and trains 5 epochs on the new batch rows plus 30,000 random `train.txt` images.
  - The class always comes from the batch's `label` column.
  - Batch rows that point at test images are dropped, so the model never trains on test data.
- **Benchmark**: times one epoch on 1 GPU and one on 2 GPUs. `tools/push_kernel.sh benchmark` runs this as a separate Kaggle notebook.

**Parallelism:** `torchrun` starts one process per GPU. Each process gets its own shard of the data through `DistributedSampler`, and DDP averages the gradients with an NCCL all-reduce after every step. Test evaluation is also split across the two GPUs, and the results are combined with an all-reduce. Further speedups:
- mixed precision (fp16)
- channels-last memory layout
- training images pre-resized once to a 256 px short side
- normalisation done on the GPU, so the 4 CPU cores only decode JPEGs

**Outputs:**
- `model.pt`: the weights, class list and the model's own metrics
- `metrics.json`: what the app's `/accuracy` endpoint reports
- `split/train.txt`, `split/test.txt`

### Serving (`app/`, `Dockerfile`)

`GET /accuracy` returns `accuracy`, `model_version`, `trained_on_batch`, `gpus`, `train_minutes` and `student_id` from the packaged `metrics.json`.

`POST /predict` takes the multipart field `image` and returns `{"label", "confidence"}`. It uses the same preprocessing as the test evaluation: resize to 256, then centre-crop to 224.

### Pipeline (`jenkins/build.sh`)

On each push, Jenkins runs these steps:

1. **Find the batch.** `git diff --name-only HEAD~1 HEAD -- data/` finds the CSV that the latest commit added or changed. If there is none, the build stops.
2. **Upload it.** The CSV is uploaded as a new version of the private dataset `<kaggle-user>/fa23-bcs-054-batch`, and the script waits until `kaggle datasets status` reports `ready`.
3. **Start the retrain.** `kaggle kernels push -p <staged kaggle/> --accelerator NvidiaTeslaT4` starts the run. The staged `train.py` carries the build tag and a copy of the batch, in case Kaggle still attaches the previous dataset version.
4. **Wait for it.** `kaggle kernels status` is polled every 30 s. After 40 minutes, or on a Kaggle error, the build fails.
5. **Download the results.** `kaggle kernels output` fetches `model.pt` and `metrics.json`.
6. **Gate.** The new accuracy is compared with `curl $APP_URL/accuracy`; if the app is down, its accuracy counts as 0.
   - **Better:**
     - upload `model.pt` as a new version of the checkpoint dataset
     - `docker build`, then push `:latest` and `:build-$BUILD_NUMBER`
     - `docker rm -f food101-app`, then `docker run -d --restart always -p 8000:8000`
     - print `model deployed`
   - **Not better:** print `model rejected` and finish successfully without deploying anything.

## Setup, in order

1. **Kaggle.**
   - Use a phone-verified account.
   - Put your API token in `~/.kaggle/kaggle.json`, or export `KAGGLE_USERNAME` together with `KAGGLE_KEY` or `KAGGLE_API_TOKEN`.
   - Run `pip install kaggle`.
2. `tools/kaggle_bootstrap.sh`: creates the private `fa23-bcs-054-batch` and `fa23-bcs-054-checkpoint` datasets and writes your username into `kaggle/kernel-metadata.json`.
3. `tools/push_kernel.sh benchmark`: about 15 minutes. Gives the 1-GPU vs 2-GPU epoch times.
4. `tools/push_kernel.sh first`: about 1 hour. Saves `model/model.pt`, `model/metrics.json`, `train.txt` and `test.txt`.
5. Optional: `tools/fetch_meta.sh && python3 split.py config/FA23-BCS-054.json food-101-meta .` runs `split.py` locally. Its output must match the kernel's `split/` files.
6. `docker login`, then `DOCKERHUB_USER=<you> tools/deploy_initial.sh`. This uploads the first checkpoint and pushes `:latest` and `:build-0`.
7. **VM** (Ubuntu, at least 4 GB RAM; open ports 22, 8080 and 8000):
   - Run `git clone …` followed by `sudo bash tools/vm_setup.sh`.
   - Start the app with `docker run -d --name food101-app --restart always -p 8000:8000 <you>/fa23-bcs-054-food101:latest`.
8. **Jenkins** (`http://<vm-ip>:8080`):
   - Plugins: Git, GitHub, Credentials Binding, Plain Credentials, Timestamper.
   - Under Credentials, add two "Secret text" credentials: `kaggle-api-token` (Kaggle API token) and `dockerhub-token` (Docker Hub access token).
   - Create a Freestyle job named `pdc-a2-fa23-bcs-054`. [jenkins/job-config.xml](jenkins/job-config.xml) is its exact configuration (`jenkins-cli create-job pdc-a2-fa23-bcs-054 < jenkins/job-config.xml`):
     - **SCM:** Git, URL of this repository, branch `*/main`.
     - **Trigger:** "GitHub hook trigger for GITScm polling".
     - **Build Environment:** "Use secret text(s) or file(s)". Bind `kaggle-api-token` to `KAGGLE_API_TOKEN` and `dockerhub-token` to `DOCKERHUB_TOKEN`.
     - **Build step:** "Execute shell": export `KAGGLE_USERNAME`, `DOCKERHUB_USER` and `APP_URL`, then run `bash jenkins/build.sh`.
   - Under Manage Jenkins → Security → Authorization, choose "Logged-in users can do anything" and tick "Allow anonymous read access".
9. **GitHub:**
   - Add the webhook `http://<vm-ip>:8080/github-webhook/` (content type `application/json`, push events).
   - Add the instructor as a collaborator.
10. **Self-test.** Run `python3 tools/make_test_batch.py --name batch_selftest_01 --n 1000`, then commit and push. Watch the Jenkins build.

## Local checks

`PY=<python with torch, torchvision, fastapi, httpx> tools/smoke_test.sh` runs the whole code path on CPU against a tiny fake Food-101:
- first run with 2 DDP processes on gloo
- retrain with a batch
- benchmark
- the web app
