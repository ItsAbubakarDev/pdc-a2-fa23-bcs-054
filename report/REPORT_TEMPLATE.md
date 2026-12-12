<!--
Fill in every [ ... ], add the screenshots, export to PDF as FA23-BCS-054.pdf (max 6 pages,
at least 8 screenshots) and upload to the CUI portal. Keep the five section headings exactly.
Screenshot checklist (S1-S10):
  S1 Kaggle notebook log showing "GPU count: 2" + nvidia-smi (2x Tesla T4)
  S2 Kaggle log of the first run: epoch lines + "TEST top-1 accuracy" + train time
  S3 Kaggle benchmark log: 1-GPU vs 2-GPU epoch time + SPEEDUP line
  S4 Jenkins job: Source Code Management (Git URL, branch)
  S5 Jenkins job: Build Triggers (GitHub hook trigger) + Build Environment (credential bindings)
  S6 Jenkins job: Build step (Execute shell: bash jenkins/build.sh)
  S7 Jenkins Credentials page (Kaggle + Docker Hub, secrets hidden)
  S8 GitHub webhook page with a green tick (recent delivery 200)
  S9 Docker Hub repository showing tags latest and build-N
  S10 Browser/curl output of /accuracy and /predict from the VM's public IP
  S11 Jenkins build history / console log ending in "model deployed" or "model rejected"
-->

# PDC Assignment 2: Food-101 multi-GPU training and automated retraining

**Muhammad Abubakar, FA23-BCS-054** · CSC334 Parallel and Distributed Computing · Instructor: Qasim Malik

**GitHub:** github.com/[user]/pdc-a2-fa23-bcs-054 · **Docker Hub:** hub.docker.com/r/[user]/fa23-bcs-054-food101 · **App:** http://[vm-ip]:8000 · **Jenkins:** http://[vm-ip]:8080

## Architecture

![Pipeline architecture](architecture.png)

**Training.** A Kaggle notebook on GPU T4 x2 fine-tunes an ImageNet-pretrained ResNet-50. It uses data parallelism with PyTorch DistributedDataParallel: `torchrun` starts one process per GPU, and each process trains on its own shard of every epoch, chosen by `DistributedSampler`. After each backward pass the gradients are averaged across the two GPUs with an NCCL all-reduce, so both model replicas stay identical. Each step processes a global batch of 256 images (128 per GPU). Mixed precision (fp16) and channels-last layout use the T4 tensor cores. The images stay on Kaggle and are read from the attached `dansbecker/food-101` dataset. GitHub, Jenkins and the Docker image only carry image IDs.

**Serving.** A FastAPI app (`GET /accuracy`, `POST /predict`) runs in a Docker container on [AWS EC2 t3.medium / …] with `--restart always`. The model and its `metrics.json` are packaged inside the image, so `/accuracy` always describes the model being served.

**Automation.** A push to `data/` triggers the GitHub webhook, which starts the Jenkins Freestyle job:
1. upload the batch as a new Kaggle dataset version
2. `kaggle kernels push` (T4 x2) to start the retrain
3. poll the run's status
4. download `model.pt` and `metrics.json`
5. gate: compare with the running app; if better, upload the checkpoint, build and push the image, and replace the container

## Jenkins

[S4: SCM screenshot] [S5: trigger and credential-bindings screenshot] [S6: build step screenshot] [S7: credentials] [S8: GitHub webhook]

- **SCM:** Git, `https://github.com/[user]/pdc-a2-fa23-bcs-054.git`, branch `*/main`
- **Build trigger:** GitHub hook trigger for GITScm polling; webhook `http://[vm-ip]:8080/github-webhook/`
- **Secrets:** Kaggle API key and Docker Hub access token are stored in Jenkins Credentials and injected as environment variables by the Credentials Binding plugin
- **Build step:** Execute shell, `bash jenkins/build.sh`
- **Visibility:** "Logged-in users can do anything" with "Allow anonymous read access"

Shell script (`jenkins/build.sh`, main part):

```bash
[paste jenkins/build.sh here; it can be shortened to the five numbered steps if space is tight]
```

## Dockerfile

```dockerfile
[paste Dockerfile]
```

`kaggle/kernel-metadata.json`:

```json
[paste kernel-metadata.json]
```

[S9: Docker Hub tags screenshot] [S10: /accuracy and /predict responses]

## Console log

The console output of one complete Jenkins build, triggered by pushing `data/[batch_selftest_01].csv`:

```text
[paste the Jenkins console output of one full build, from "Started by GitHub push" to "model deployed" or "model rejected" and "Finished: SUCCESS"]
```

[S11: build history / console screenshot]

## Speedup

| Measurement | Value |
|---|---|
| One epoch on 1 GPU (T4), 70,700 images | [ ] s ([ ] img/s) |
| One epoch on 2 GPUs (T4 x2, DDP) | [ ] s ([ ] img/s) |
| Speedup = T(1) / T(2); efficiency = speedup / 2 | [ ]x; [ ] |
| First training on Kaggle (ImageNet weights, [N] epochs, all of train.txt) | [ ] min, test accuracy [ ] |
| Retrain on Kaggle (5 epochs, 1,000 batch rows + 30,000 train images) | [ ] min, test accuracy [ ] |
| Retrain vs. first training time | [ ]x faster |

[S1: GPU count screenshot] [S2: first run log] [S3: benchmark log]

**Discussion.** [2–4 sentences, for example: 2 GPUs gave [x]x instead of the ideal 2x. Each step adds a gradient all-reduce of about 100 MB (25.6M fp32 parameters), and the Kaggle machine has only 4 CPU cores to decode JPEGs for both GPUs, so the input pipeline rather than the GPUs limits throughput. Pre-resizing the images once and normalising on the GPU reduce the CPU load. The retrain is about [y]x faster than the first run because it processes [5 × 31k ≈ 155k] images instead of [N × 70.7k] and starts from a trained model.]
