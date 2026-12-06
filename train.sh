#!/bin/bash
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
# 每次训练使用新目录，保留已有结果。
python - <<'PY'
import json
from datetime import datetime
from pathlib import Path

配置 = json.loads(Path('config/demo.json').read_text())
配置['name'] = 'demo_train_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
Path('config/demo_train.json').write_text(json.dumps(配置, ensure_ascii=False, indent=2))
print('本次实验：', 配置['name'])
PY
python run.py --config config/demo_train.json --stage train
