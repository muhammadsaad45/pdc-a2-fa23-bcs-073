"""Run in a Kaggle notebook (internet on) that has Food-101 and your test.txt.
Usage: python check_api.py http://VM_IP:8000 test.txt /path/to/food-101
"""
import random
import sys
from pathlib import Path

import requests

url, test_file, food = sys.argv[1].rstrip("/"), sys.argv[2], Path(sys.argv[3])
ids = random.sample([l.strip() for l in open(test_file) if l.strip()], 200)
correct = 0
for i in ids:
    with open(food / "images" / f"{i}.jpg", "rb") as f:
        r = requests.post(f"{url}/predict", files={"image": f}, timeout=60)
    r.raise_for_status()
    correct += r.json()["label"] == i.split("/")[0]
reported = requests.get(f"{url}/accuracy", timeout=30).json()
print(reported)
print(f"/predict accuracy on 200 test images: {correct / 200:.3f}")
