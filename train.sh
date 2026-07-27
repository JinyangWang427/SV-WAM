#!/usr/bin/env bash
set -euo pipefail

python train.py --config svwam.configs.autodrive_6view_train_448x224_2hz_softdac_action12 "$@"
