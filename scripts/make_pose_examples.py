"""Figure of YOLOv8 keypoints on PIE pedestrians (fig_pose_examples.jpg): six overlay crops side by side.

The crops come from the pose extractor's overlay option, which draws the skeleton on the annotated box:
    python scripts/extract_pose.py --vis 20          # writes data/cache/pose_vis/<crop>.jpg
    python scripts/make_pose_examples.py             # writes runs/figures/fig_pose_examples.jpg

The image shows PIE frames, so it goes to the git-ignored runs/ folder and is not committed.
"""
import argparse
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# The six crops in the figure: <set>_<video>_<frame>_<PIE pedestrian id>.
CROPS = [
    "set04_video_0008_1425_4_8_1371",
    "set03_video_0006_2025_3_6_432",
    "set01_video_0004_435_1_4_105",
    "set03_video_0011_465_3_11_695",
    "set06_video_0005_690_6_5_1856",
    "set04_video_0013_1770_4_13_1636",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vis-dir", default=str(ROOT / "data/cache/pose_vis"))
    ap.add_argument("--out", default=str(ROOT / "runs/figures/fig_pose_examples.jpg"))
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--gap", type=int, default=16)
    a = ap.parse_args()

    ims = []
    for c in CROPS:
        im = Image.open(Path(a.vis_dir) / f"{c}.jpg").convert("RGB")
        ims.append(im.resize((round(im.width * a.height / im.height), a.height), Image.LANCZOS))
    strip = Image.new("RGB", (sum(i.width for i in ims) + a.gap * (len(ims) - 1), a.height), (31, 35, 40))
    x = 0
    for im in ims:
        strip.paste(im, (x, 0))
        x += im.width + a.gap
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    strip.save(a.out, quality=92)
    print(a.out, strip.size)


if __name__ == "__main__":
    main()
