"""Draws report/architecture.png - the whole pipeline (python3 report/make_architecture.py)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED = "#1f2933", "#52606d"
C_GIT, C_CI, C_KAG, C_HUB, C_APP = "#e8eef7", "#fdf1dc", "#e3f4ea", "#ede7f6", "#fde8e8"
fig, ax = plt.subplots(figsize=(14, 7.6), dpi=200)
ax.set_xlim(0, 142); ax.set_ylim(0, 76); ax.axis("off")


def box(x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                fc=color, ec=INK, lw=1.2))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=10.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.6, "\n".join(lines), ha="center", va="top", fontsize=8.2,
            color=MUTED, linespacing=1.45)


def arrow(p, q, label="", off=(0, 1.4), rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.3, color=INK,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if label:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label, ha="center",
                fontsize=7.8, color=INK, bbox=dict(fc="white", ec="none", pad=0.6))


# region: cloud VM
ax.add_patch(FancyBboxPatch((40, 2), 48, 49, boxstyle="round,pad=0.4,rounding_size=2", fc="none",
                            ec=MUTED, lw=1, ls="--"))
ax.text(42, 49, "Cloud VM (Ubuntu, Docker)", fontsize=9, color=MUTED, style="italic", va="top")

box(2, 56, 30, 17, "Grader / Developer", ["git push data/batch_01.csv", "(image_id,label, ~1,000 rows)",
                                            "GET /accuracy, POST /predict"], "#f4f5f7")
box(44, 56, 40, 17, "GitHub: pdc-a2-fa23-bcs-054", ["config/, split.py, data/, kaggle/,", "app/, Dockerfile, jenkins/build.sh",
                                                    "webhook -> :8080/github-webhook/"], C_GIT)
box(44, 26, 40, 21, "Jenkins Freestyle job (:8080)", ["1 git diff HEAD~1 -- data/ -> batch",
                                                      "2 kaggle datasets version + status",
                                                      "3 kaggle kernels push (T4 x2) + poll",
                                                      "4 kaggle kernels output",
                                                      "5 gate: new acc > curl /accuracy ?"], C_CI)
box(44, 4, 40, 17, "App container :8000 -> FastAPI", ["model.pt + metrics.json baked in",
                                                       "GET /accuracy  POST /predict",
                                                       "docker run --restart always"], C_APP)
box(106, 46, 34, 27, "Kaggle notebook (GPU T4 x2)", ["train.py, torchrun, 2 processes",
                                                     "DDP: GPU0 | GPU1, NCCL all-reduce",
                                                     "first run: ResNet-50, 15-20 epochs",
                                                     "retrain: 5 epochs, batch + 30k",
                                                     "writes model.pt, metrics.json"], C_KAG)
box(106, 22, 34, 18, "Kaggle datasets", ["dansbecker/food-101 (images)", "<user>/fa23-bcs-054-batch",
                                         "<user>/fa23-bcs-054-checkpoint"], C_KAG)
box(106, 2, 34, 15, "Docker Hub (public)", ["<user>/fa23-bcs-054-food101", ":latest  :build-N"], C_HUB)

arrow((32, 66), (44, 66), "push batch")
arrow((64, 56.4), (64, 47.6), "webhook", off=(5, 0))
arrow((84.4, 45), (105.6, 60), "(2) kernels push", off=(-3.5, 2.2))
arrow((105.6, 52), (84.4, 41), "(4) model.pt + metrics.json", off=(3, -3.6))
arrow((84.4, 36), (105.6, 36), "(1) batch -> new version", off=(0, 1.4))
arrow((84.4, 31), (105.6, 29), "(5) checkpoint, if better", off=(0, -3.6), ls="--")
arrow((84.4, 27), (105.6, 11), "(5) docker push :latest :build-N", off=(3.5, -2.5))
arrow((123, 46), (123, 40.4), "mounts", off=(5, 0), ls="--")
arrow((64, 26), (64, 21.6), "(5) docker run, if better", off=(10, 0))
arrow((58, 21.6), (58, 26), "", ls="--")
ax.text(57, 23.2, "curl /accuracy", fontsize=7.4, color=INK, ha="right")
arrow((44, 12), (24, 56), "HTTP", off=(-4, 0), rad=-0.15)
ax.text(71, 0.2, "Food-101 images never leave Kaggle; GitHub, Jenkins and the image only carry image IDs.",
        ha="center", fontsize=7.6, color=MUTED, style="italic")

out = Path(__file__).with_name("architecture.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("wrote", out)
