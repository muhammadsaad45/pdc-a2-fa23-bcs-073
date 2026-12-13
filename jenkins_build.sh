#!/bin/bash
# Paste into the Jenkins "Execute shell" box.
# Needs credential variables: KAGGLE_API_TOKEN, DH_USER, DH_TOKEN
set -euo pipefail
export PATH="/opt/kaggle/bin:$PATH"

KUSER="msezu1"
ID="fa23-bcs-073"
KERNEL="$KUSER/$ID-train"
BATCH_DS="$KUSER/$ID-batch"
CKPT_DS="$KUSER/$ID-checkpoint"
IMAGE="$DH_USER/$ID-food101"
APP_URL="http://localhost:8000"

dataset_meta() {
  local folder="$1"
  local dataset_id="$2"
  local numeric_id
  local dataset_title

  case "$dataset_id" in
    "$KUSER/$ID-batch")
      numeric_id=14348564
      dataset_title="fa23-bcs-073-batch"
      ;;
    "$KUSER/$ID-checkpoint")
      numeric_id=14348583
      dataset_title="FA23 BCS 073 Food101 Checkpoint"
      ;;
    *)
      echo "Unknown dataset: $dataset_id"
      return 1
      ;;
  esac

  cat > "$folder/dataset-metadata.json" <<EOF
{
  "id_no": $numeric_id,
  "title": "$dataset_title",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF
}

echo "== 0. Find the new batch"
BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep '\.csv$' | head -n1 || true)
if [ -z "$BATCH" ]; then echo "No new batch in this commit, stopping."; exit 0; fi
NAME=$(basename "$BATCH" .csv)
echo "Batch: $BATCH"
rm -rf work model
mkdir -p work/batch work/ckpt work/out model

echo "== 1. Upload batch as a new dataset version"
cp "$BATCH" work/batch/
echo "$BUILD_NUMBER" > "work/batch/run_$BUILD_NUMBER.txt"
dataset_meta work/batch "$BATCH_DS" "$ID-batch"
kaggle datasets version -p work/batch -m "build $BUILD_NUMBER $NAME"
READY=0
for _ in $(seq 60); do
  sleep 10
  S=$(kaggle datasets status "$BATCH_DS" 2>&1 || true)
  F=$(kaggle datasets files "$BATCH_DS" 2>&1 || true)
  echo "status: $S"
  if [[ "${S,,}" == *ready* && "$F" == *"run_$BUILD_NUMBER.txt"* ]]; then READY=1; break; fi
done
[ "$READY" = 1 ] || { echo "Dataset never became ready"; exit 1; }

echo "== 2. Start retraining on Kaggle (T4 x2)"
mkdir -p work/kernel

cp kaggle/train.py work/kernel/train.py
cp kaggle/kernel-metadata.json work/kernel/kernel-metadata.json

sed -i \
  -e "s/^RUN_ID = .*/RUN_ID = \"$BUILD_NUMBER\"/" \
  -e "s/^BATCH_NAME = .*/BATCH_NAME = \"$NAME\"/" \
  work/kernel/train.py

echo "Kernel files prepared:"
ls -lh work/kernel/
PUSH=$(kaggle kernels push -p work/kernel --accelerator NvidiaTeslaT4 -t 2400 2>&1) || { echo "$PUSH"; exit 1; }
echo "$PUSH"
[[ "${PUSH,,}" == *"successfully pushed"* && "${PUSH,,}" != *"not valid"* ]] || exit 1

echo "== 3. Wait for Kaggle (40 min max)"
sleep 60   # otherwise we may read the PREVIOUS run's status
DEADLINE=$(( $(date +%s) + 2400 ))
FAILED='status "(kernelworkerstatus\.)?(error|cancel)'
while true; do
  S=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  echo "$S"
  S=${S,,}
  if [[ "$S" == *'kernelworkerstatus.complete'* || "$S" == *'status "complete"'* ]]; then break; fi
  if [[ "$S" =~ $FAILED ]]; then
    kaggle kernels output "$KERNEL" -p work/out || true
    tail -c 4000 work/out/*.log || true
    exit 1
  fi
  (( $(date +%s) < DEADLINE )) || { echo "Timed out"; exit 1; }
  sleep 30
done

echo "== 4. Download results"
kaggle kernels output "$KERNEL" -p work/out
test -s work/out/model.pt
[ "$(jq -r .run_id work/out/metrics.json)" = "$BUILD_NUMBER" ] || { echo "Stale output"; exit 1; }

echo "== 5. Gate"
NEW=$(jq -r .accuracy work/out/metrics.json)
OLD=$(curl -sf --max-time 30 "$APP_URL/accuracy" | jq -r .accuracy) || OLD=0
echo "new accuracy=$NEW  running accuracy=$OLD"

if awk -v n="$NEW" -v o="$OLD" 'BEGIN { exit !(n + 0 > o + 0) }'; then
  cp work/out/model.pt work/out/metrics.json work/ckpt/
  cp work/out/model.pt work/out/metrics.json model/
  dataset_meta work/ckpt "$CKPT_DS" "$ID-checkpoint"
  kaggle datasets version -p work/ckpt -m "build $BUILD_NUMBER accuracy $NEW"

  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  echo "$DH_TOKEN" | docker login -u "$DH_USER" --password-stdin
  docker push "$IMAGE:build-$BUILD_NUMBER"
  docker push "$IMAGE:latest"
  docker rm -f food101 || true
  docker run -d --name food101 --restart always -p 8000:8000 "$IMAGE:latest"

  for _ in $(seq 30); do sleep 4; curl -sf "$APP_URL/accuracy" && break; done; echo
  [ "$(curl -sf "$APP_URL/accuracy" | jq -r .model_version)" = "build-$BUILD_NUMBER" ]
  docker image prune -f
  echo "model deployed"
else
  echo "model rejected"
fi
