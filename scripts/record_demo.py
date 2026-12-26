"""Records the README animation: the same parts, the same policy and the same delay, with and without
Tendon's timing. Usage: python scripts/record_demo.py [delay_ms] [out.gif]"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tendon_ai.camera import Camera
from tendon_ai.engine import BLENDED, FROM_START, Engine
from tendon_ai.episode import Setup
from tendon_ai.intent import Sender
from tendon_ai.policy import DT, Policy

W, H, FPS, SECONDS = 400, 330, 20, 4.5
PARTS = [1_000_000, 1_000_001, 1_000_002]


def film(mode, plan_ahead, delay, policy, eye, big, title, color, font):
    engine, frames, score = Engine(mode), [], 0
    for n, seed in enumerate(PARTS):
        setup = Setup.random(seed)
        engine.reset(setup.part_x, setup.part_y, setup.belt_speed)
        engine.link(delay)
        sender, poses, done = Sender(delay / 1000 if plan_ahead else 0.0), [], False
        every = max(100, int(np.ceil(delay / 100)) * 100)
        for ms in range(0, int(SECONDS * 1000), 50):
            poses.append(engine.qpos())
            s = engine.status()
            if ms % every == 0:
                images = eye.shoot(poses[-1]).copy(), eye.shoot(poses[max(0, len(poses) - 5)]).copy()
                intent = sender.intent(s.time, s.cmd_pos, s.cmd_vel, s.last_chunk)
                engine.send(sender.pack(s.time, DT, policy.plan(*images, intent, s.grip)))
            if s.in_bin and not done:
                done, score = True, score + 1
            im = Image.fromarray(big.shoot(poses[-1]))
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, W, 30), fill=(24, 27, 31))
            d.text((10, 6), title, fill=color, font=font)
            d.text((W - 10, 6), f"{score} of {n + done}", fill="white", font=font, anchor="ra")
            frames.append(im)
            engine.step(50)
    return frames


def main():
    delay = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/demo.gif"
    font = ImageFont.load_default(size=16)
    policy, eye, big = Policy(threads=2), Camera(), Camera("demo", W, H, pretty=True)
    a = film(FROM_START, False, delay, policy, eye, big, f"Play on arrival, {delay} ms late",
             (255, 170, 120), font)  # fmt: skip
    b = film(BLENDED, True, delay, policy, eye, big, f"Tendon, {delay} ms late", (130, 220, 170), font)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{2 * W + 4}x{H}", "-r", str(FPS), "-i", "-", "-vf",
         "fps=10,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
         "[b][p]paletteuse=dither=none:diff_mode=rectangle", str(out)], stdin=subprocess.PIPE)  # fmt: skip
    for x, y in zip(a, b):
        im = Image.new("RGB", (2 * W + 4, H), "white")
        im.paste(x, (0, 0))
        im.paste(y, (W + 4, 0))
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    ff.wait()
    print(out, round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
