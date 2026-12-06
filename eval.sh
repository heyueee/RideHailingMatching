#!/bin/bash
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
# 评估最近一次演示训练的模型。
python run.py --config config/demo_train.json --stage evaluate
