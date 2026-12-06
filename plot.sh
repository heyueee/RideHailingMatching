#!/bin/bash
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
python run.py --config config/demo_train.json --stage plot
# 画图完成后打开本次实验的图片目录。
python - <<'PY'
import json
import subprocess
from pathlib import Path

配置 = json.loads(Path('config/demo_train.json').read_text())
目录 = Path('results') / 配置['name'] / f"seed_{配置['seed']}" / 'figures'
subprocess.run(['open', str(目录)], check=True)
PY
