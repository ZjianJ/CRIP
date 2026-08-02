from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle


def add_box(ax, xy, width, height, text, fc="#F8FAFC", ec="#CBD5E1", fontsize=10, weight="normal"):
    x, y = xy
    rect = Rectangle((x, y), width, height, facecolor=fc, edgecolor=ec, linewidth=1.2)
    ax.add_patch(rect)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight)
    return rect


def add_arrow(ax, start, end, color="#334155"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=14,
            linewidth=1.4,
            color=color,
        )
    )


def add_tiny_heatmap(ax, x, y, size, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    values = rng.normal(loc=0.5, scale=0.18, size=(5, 5)) * scale
    values = np.clip(values, 0, 1)
    ax.imshow(values, extent=(x, x + size, y, y + size), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.add_patch(Rectangle((x, y), size, size, facecolor="none", edgecolor="#64748B", linewidth=0.8))


def add_profile_bars(ax, x, y, width, height, values, color, title, classes):
    ax.text(x + width / 2, y + height + 0.18, title, ha="center", va="bottom", fontsize=10, fontweight="bold")
    max_value = max(max(values), 1e-6)
    bar_w = width / len(values) * 0.62
    gap = width / len(values)
    for idx, value in enumerate(values):
        bx = x + idx * gap + (gap - bar_w) / 2
        bh = height * value / max_value
        ax.add_patch(Rectangle((bx, y), bar_w, bh, facecolor=color, edgecolor="none", alpha=0.86))
        ax.text(bx + bar_w / 2, y - 0.10, classes[idx], ha="center", va="top", fontsize=8, rotation=35)
    ax.plot([x, x + width], [y, y], color="#334155", linewidth=1.0)
    ax.plot([x, x], [y, y + height], color="#334155", linewidth=1.0)


def main():
    out_dir = Path("class_selectivity_profile_validation/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(15.5, 7.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.axis("off")

    classes = ["airplane", "bicycle", "chair", "clock"]
    class_colors = ["#DBEAFE", "#DCFCE7", "#FEF3C7", "#FCE7F3"]

    ax.text(8, 7.55, "Class-Selectivity Profile of a Channel", ha="center", fontsize=18, fontweight="bold")
    ax.text(
        8,
        7.12,
        "A profile is the vector of class-wise average responses of one channel.",
        ha="center",
        fontsize=11,
        color="#475569",
    )

    add_box(ax, (0.45, 5.95), 2.7, 0.55, "Held-out images", fc="#EFF6FF", ec="#93C5FD", fontsize=11, weight="bold")
    for i, cls in enumerate(classes):
        y = 5.25 - i * 0.62
        add_box(ax, (0.55, y), 0.72, 0.42, cls.split("i")[0] if cls == "bicycle" else cls[:4], fc=class_colors[i], fontsize=8)
        ax.text(1.42, y + 0.21, f"class: {cls}", ha="left", va="center", fontsize=9)
        ax.add_patch(Rectangle((2.55, y + 0.06), 0.20, 0.20, facecolor=class_colors[i], edgecolor="#94A3B8", linewidth=0.7))
        ax.add_patch(Rectangle((2.80, y + 0.06), 0.20, 0.20, facecolor=class_colors[i], edgecolor="#94A3B8", linewidth=0.7))

    add_arrow(ax, (3.25, 4.25), (4.15, 4.25))

    add_box(ax, (4.25, 5.95), 2.25, 0.55, "CNN model", fc="#F0FDF4", ec="#86EFAC", fontsize=11, weight="bold")
    add_box(ax, (4.30, 5.00), 2.15, 0.42, "select channel k", fc="#F8FAFC", ec="#CBD5E1", fontsize=9)
    ax.text(5.38, 4.65, "activation maps", ha="center", fontsize=9, color="#475569")
    scales = [0.92, 0.82, 0.33, 0.20]
    for i, scale in enumerate(scales):
        add_tiny_heatmap(ax, 4.55 + (i % 2) * 0.78, 3.78 - (i // 2) * 0.72, 0.52, 10 + i, scale=scale)

    add_arrow(ax, (6.65, 4.25), (7.55, 4.25))

    add_box(ax, (7.75, 5.95), 2.45, 0.55, "Spatial average", fc="#FFF7ED", ec="#FDBA74", fontsize=11, weight="bold")
    ax.text(8.98, 5.45, r"$a_{n,k} = mean_{h,w}(F_{n,k,h,w})$", ha="center", fontsize=11)
    values = [0.90, 0.82, 0.24, 0.16]
    for i, value in enumerate(values):
        y = 4.95 - i * 0.48
        ax.add_patch(Rectangle((8.05, y), 1.55 * value, 0.20, facecolor="#FB923C", edgecolor="none", alpha=0.82))
        ax.text(9.82, y + 0.10, f"{value:.2f}", ha="left", va="center", fontsize=8)
        ax.text(7.92, y + 0.10, classes[i][:3], ha="right", va="center", fontsize=8, color="#475569")

    add_arrow(ax, (10.35, 4.25), (11.25, 4.25))

    add_box(ax, (11.45, 5.95), 3.75, 0.55, "Average by class", fc="#FDF2F8", ec="#F9A8D4", fontsize=11, weight="bold")
    ax.text(13.32, 5.43, r"$p_k(c)=mean_{n:y_n=c}(a_{n,k})$", ha="center", fontsize=11)
    add_profile_bars(
        ax,
        11.75,
        3.55,
        3.1,
        1.35,
        [0.90, 0.80, 0.22, 0.14],
        "#E11D48",
        r"profile $p_k$",
        classes,
    )
    ax.text(13.30, 2.90, r"$p_k = [0.90,\ 0.80,\ 0.22,\ 0.14]$", ha="center", fontsize=10, color="#334155")

    ax.plot([0.45, 15.25], [2.35, 2.35], color="#CBD5E1", linewidth=1.0)
    ax.text(0.55, 2.14, "Semantic similarity between two channels", ha="left", fontsize=12, fontweight="bold")

    add_profile_bars(
        ax,
        1.05,
        0.32,
        3.15,
        1.05,
        [0.90, 0.78, 0.22, 0.13],
        "#2563EB",
        "Target channel i",
        classes,
    )
    add_profile_bars(
        ax,
        5.30,
        0.32,
        3.15,
        1.05,
        [2.10, 1.86, 0.56, 0.31],
        "#059669",
        "Source channel j",
        classes,
    )
    add_arrow(ax, (8.75, 1.18), (10.00, 1.18))
    add_box(
        ax,
        (10.25, 0.78),
        4.45,
        0.82,
        r"Profile similarity = Pearson($p_i^t$, $p_j^s$)",
        fc="#F8FAFC",
        ec="#CBD5E1",
        fontsize=11,
        weight="bold",
    )
    ax.text(
        12.48,
        0.40,
        "High value means the two channels prefer similar classes.",
        ha="center",
        fontsize=9,
        color="#475569",
    )

    fig.savefig(out_dir / "class_selectivity_profile_schematic.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "class_selectivity_profile_schematic.pdf", bbox_inches="tight")
    plt.close(fig)
    print((out_dir / "class_selectivity_profile_schematic.png").resolve())
    print((out_dir / "class_selectivity_profile_schematic.pdf").resolve())


if __name__ == "__main__":
    main()
