"""Trains the policy by imitation, with DAgger. Needs PyTorch; about half an hour on two CPU cores.

Round 0: the teacher drives, with random nudges, and we record pictures and its plans.
Later rounds: the policy drives and gets into its own kind of trouble, and the teacher says what it
would have done there. Without this step small errors pile up into states the policy has never seen.

    python -m tendon_ai.train --out models/policy.onnx
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import expert
from .camera import HEIGHT, WIDTH, Camera
from .engine import Engine
from .episode import Setup, run, teacher
from .policy import ARM_FEATURES, HORIZON, arm_features, to_plan

TEST_SEEDS = 1_000_000  # seeds from here on are kept for testing and never trained on


class Net(nn.Module):
    def __init__(self, points=16, hidden=320):
        super().__init__()
        # The normalisation layers matter: without them the network took far longer to find the part.
        self.eye = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.ReLU(),
            nn.Conv2d(16, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.GroupNorm(4, 24), nn.ReLU(),
            nn.Conv2d(24, points, 1),
        )  # fmt: skip
        h, w = HEIGHT // 2, WIDTH // 2
        self.register_buffer("gx", torch.linspace(-1, 1, w).repeat(h))
        self.register_buffer("gy", torch.linspace(-1, 1, h).repeat_interleave(w))
        self.sharpness = nn.Parameter(torch.full((points, 1), 3.0))
        seen = points * 3
        self.where = nn.Sequential(nn.Linear(seen * 2, 128), nn.ReLU(), nn.Linear(128, 5))
        self.body = nn.Sequential(
            nn.Linear(seen * 2 + 5 + ARM_FEATURES, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, HORIZON * 4),
        )  # fmt: skip

    def look(self, image):
        """Each channel finds one spot in the picture: its x, its y, and how sure it is."""
        a = self.eye(image).flatten(2)
        p = F.softmax(a * self.sharpness, dim=-1)
        return torch.cat([(p * self.gx).sum(-1), (p * self.gy).sum(-1), torch.tanh(a.amax(-1))], 1)

    def forward(self, images, arm):
        x = images.permute(0, 1, 4, 2, 3).float() / 255.0 - 0.5
        n = x.shape[0]
        seen = self.look(x.reshape(n * 2, 3, HEIGHT, WIDTH).contiguous()).reshape(n, -1)
        where = self.where(seen)  # an extra task: say where the part is and how fast it moves
        plan = self.body(torch.cat([seen, where, arm], 1)).reshape(n, HORIZON, 4)
        return plan, where


class Memory:
    """All recorded samples. Pictures are stored once and referred to by index."""

    def __init__(self):
        self.pictures, self.pairs, self.arm, self.plan, self.where = [], [], [], [], []

    def recorder(self):
        start = len(self.pictures)

        def record(images, intent, s, setup):
            i = len(self.pictures)
            self.pictures.append(images[0])
            self.pairs.append((i, max(start, i - 2)))
            self.arm.append(arm_features(intent, s.grip))
            target = expert.plan(intent, s.grip, s.part, setup.belt_speed)
            rel = target.copy()
            rel[:, :3] = (target[:, :3] - intent.start_pos) / 0.2
            self.plan.append(rel.astype(np.float32))
            moving = s.belt_speed if 0.10 < s.part[2] < 0.13 else 0.0
            x, y, z = np.clip(s.part, [0.2, -0.5, 0.0], [0.7, 0.5, 0.5])  # stay inside the picture
            self.where.append([(x - 0.5) * 5, y * 5, (z - 0.12) * 5, moving * 10, float(moving > 0)])

        return record

    def tensors(self):
        return (torch.from_numpy(np.stack(self.pictures)), torch.tensor(self.pairs),
                torch.from_numpy(np.stack(self.arm)), torch.from_numpy(np.stack(self.plan)),
                torch.tensor(self.where, dtype=torch.float32))  # fmt: skip


def as_driver(net):
    def drive(images, intent, status, setup):
        with torch.inference_mode():
            raw, _ = net(torch.from_numpy(np.stack(images))[None],
                         torch.from_numpy(arm_features(intent, status.grip))[None])  # fmt: skip
        return to_plan(raw[0].numpy(), intent)

    return drive


def nudged(drive, rng, size):
    """Drives, but now and then pushes a whole plan sideways, so recoveries get recorded too."""

    def out(images, intent, status, setup):
        plan = np.array(drive(images, intent, status, setup))
        if rng.random() < 0.25:
            plan[:, :3] += rng.normal(0, size, 3) * np.linspace(0, 1, HORIZON)[:, None]
        return plan

    return out


def fit(net, memory, steps, lr, batch=64):
    pictures, pairs, arm, plan, where = memory.tensors()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    near = torch.linspace(1.5, 0.5, HORIZON)[None, :, None]  # the first waypoints matter most
    total = 0.0
    net.train()
    for step in range(steps):
        i = torch.randint(len(pairs), (batch,))
        images = pictures[pairs[i].flatten()].reshape(batch, 2, HEIGHT, WIDTH, 3)
        out, seen = net(images, arm[i])
        loss = (F.smooth_l1_loss(out[..., :3], plan[i][..., :3], reduction="none", beta=0.05)
                * near).mean() * 10  # fmt: skip
        loss = loss + 0.15 * F.binary_cross_entropy_with_logits(out[..., 3], plan[i][..., 3])
        loss = loss + 0.5 * F.smooth_l1_loss(seen, where[i], beta=0.05)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        total += loss.item() if step >= steps - 200 else 0
    net.eval()
    return total / 200


def drive_and_record(engine, camera, memory, drive, seeds, rng, nudge):
    wins = 0
    for seed in seeds:
        lead = float(rng.choice([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]))
        r = run(engine, Setup.random(seed), nudged(drive, rng, nudge), lead=lead,
                delay_ms=lead * 1000 * rng.uniform(0.6, 1.0), camera=camera,
                on_step=memory.recorder(), max_seconds=6.0)  # fmt: skip
        wins += r.success
    return wins / len(seeds)


def test(engine, camera, drive, n, lead):
    wins = [run(engine, Setup.random(TEST_SEEDS + i), drive, lead=lead, delay_ms=lead * 1000,
                camera=camera).success for i in range(n)]  # fmt: skip
    return float(np.mean(wins))


def export(net, path):
    net.eval()
    example = (torch.zeros(1, 2, HEIGHT, WIDTH, 3, dtype=torch.uint8), torch.zeros(1, ARM_FEATURES))
    path.parent.mkdir(exist_ok=True)
    torch.onnx.export(net, example, str(path), input_names=["images", "arm"],
                      output_names=["plan", "where"], dynamo=False)  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("models/policy.onnx"))
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--episodes", type=int, default=160)
    p.add_argument("--steps", type=int, default=800)
    args = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    engine, camera, memory, net = Engine(), Camera(), Memory(), Net()
    log, seed, t0 = [], 0, time.time()
    for n in range(args.rounds + 1):
        drive = teacher if n == 0 else as_driver(net)
        count = args.episodes * (2 if n == 0 else 1)
        wins = drive_and_record(engine, camera, memory, drive, range(seed, seed + count), rng, 0.04 if n == 0 else 0.02)
        seed += count
        last = n == args.rounds
        loss = fit(net, memory, args.steps * (5 if last else 1), 1e-3 if last else 1.5e-3)
        row = dict(round=n, driver="teacher" if n == 0 else "policy", driver_success=round(wins, 3),
                   samples=len(memory.pairs), loss=round(loss, 4),
                   test_success=test(engine, camera, as_driver(net), 40, 0.2),
                   minutes=round((time.time() - t0) / 60, 1))  # fmt: skip
        log.append(row)
        print(json.dumps(row), flush=True)
        export(net, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
