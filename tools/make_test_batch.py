"""Make a self-test batch from your own train.txt.
Usage: python tools/make_test_batch.py data/train.txt data/batch_test1.csv
Do NOT call it batch_01: trained_on_batch must change when the grader pushes batch_01.
"""
import random
import sys

ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
with open(sys.argv[2], "w") as f:
    f.write("image_id,label\n")
    for i in random.sample(ids, 1000):
        f.write(f"{i},{i.split('/')[0]}\n")
print("wrote", sys.argv[2])
