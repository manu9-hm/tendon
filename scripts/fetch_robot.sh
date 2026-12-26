#!/usr/bin/env bash
# Downloads the Franka Panda model (Apache-2.0) from MuJoCo Menagerie at a fixed commit. About 36 MB.
set -euo pipefail
cd "$(dirname "$0")/../sim"
COMMIT=0b8773ab17a2472e819ac366cd9f73d4df352435
[ -f panda/panda.xml ] && { echo "sim/panda is already here"; exit 0; }
rm -rf .menagerie
git clone -q --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie .menagerie
git -C .menagerie sparse-checkout set franka_emika_panda
git -C .menagerie checkout -q "$COMMIT"
mv .menagerie/franka_emika_panda panda
rm -rf .menagerie
echo "sim/panda ready"
