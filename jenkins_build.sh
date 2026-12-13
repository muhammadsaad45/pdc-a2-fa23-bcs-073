
#!/bin/bash
set -Eeuo pipefail

export PATH="/opt/kaggle/bin:$PATH"

KUSER="msezu1"
ID="fa23-bcs-073"
KERNEL="$KUSER/$ID-train"
BATCH_DS="$KUSER/$ID-batch"
CKPT_DS="$KUSER/$ID-checkpoint"
IMAGE="$DH_USER/$ID-food101"
APP_URL="http://localhost:8000"

BACKUP=""
DEPLOYMENT_COMMITTED=0

rollback() {
  local status=$?

  if [[ -n "$BACKUP" && "$DEPLOYMENT_COMMITTED" -eq 0 ]]; then
    echo "Deployment failed. Rolling back..."

    docker rm -f food101 >/dev/null 2>&1 || true

    if docker inspect "$BACKUP" >/dev/null 2>&1; then
      docker rename "$BACKUP" food101 || true
      docker start food101 || true
      echo "Previous application restored."
    fi
  fi

  exit "$status"
}
trap rollback EXIT

dataset_meta() {
  local folder="$1"
  local dataset_id="$2"

  case "$dataset_id" in
    "$BATCH_DS")
      cat > "$folder/dataset-metadata.json" <<EOF
{
  "id_no": 14348564,
  "title": "fa23-bcs-073-batch",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF
      ;;
    "$CKPT_DS")
      cat > "$folder/dataset-metadata.json" <<EOF
{
  "id_no": 14348583,
  "title": "FA23 BCS 073 Food101 Checkpoint",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF
      ;;
    *)
      echo "Unknown dataset: $dataset_id"
      return 1
      ;;
  esac
}

echo "== 0. Detect new batch"

BATCHES=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' || true)

if [[ -z "$BATCHES" ]]; then
  echo "No new CSV batch in this commit. Nothing to do."
  exit 0
fi

if [[ $(printf '%s\n' "$BATCHES" | wc -l) -ne 1 ]]; then
  echo "Expected exactly one new CSV batch. Found multiple:"
  echo "$BATCHES"
  exit 1
fi

BATCH="$BATCHES"
NAME=$(basename "$BATCH" .csv)

echo "Batch: $BATCH"

rm -rf work model
mkdir -p work/batch work/kernel work/ckpt work/out model

echo "== 1. Upload batch to Kaggle"

cp "$BATCH" work/batch/
touch "work/batch/run_$BUILD_NUMBER.txt"

dataset_meta work/batch "$BATCH_DS"

kaggle datasets version \
  -p work/batch \
  -m "Build $BUILD_NUMBER: $NAME"

READY=0

for _ in $(seq 60); do
  sleep 10

  STATUS=$(kaggle datasets status "$BATCH_DS" 2>&1 || true)
  FILES=$(kaggle datasets files "$BATCH_DS" 2>&1 || true)

  echo "Dataset status: $STATUS"

  if [[ "${STATUS,,}" == *ready* ]] &&
     [[ "$FILES" == *"run_$BUILD_NUMBER.txt"* ]]; then
    READY=1
    break
  fi
done

if [[ "$READY" -ne 1 ]]; then
  echo "Batch dataset did not become ready."
  exit 1
fi

echo "== 2. Prepare and push Kaggle training kernel"

cp kaggle/train.py work/kernel/train.py
cp kaggle/kernel-metadata.json work/kernel/kernel-metadata.json

sed -i \
  -e "s/^RUN_ID = .*/RUN_ID = \"$BUILD_NUMBER\"/" \
  -e "s/^BATCH_NAME = .*/BATCH_NAME = \"$NAME\"/" \
  work/kernel/train.py

echo "Kernel files:"
ls -lh work/kernel/

PUSH_OUTPUT=$(kaggle kernels push \
  -p work/kernel \
  --accelerator NvidiaTeslaT4 \
  -t 2400 2>&1) || {
    echo "$PUSH_OUTPUT"
    exit 1
  }

echo "$PUSH_OUTPUT"

echo "== 3. Wait for Kaggle training (maximum 12 hours)"

sleep 60
DEADLINE=$(( $(date +%s) + 43200 ))
TRAINING_COMPLETE=0

while [[ "$(date +%s)" -lt "$DEADLINE" ]]; do
  STATUS=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  echo "$STATUS"

  LOWER_STATUS="${STATUS,,}"

  if [[ "$LOWER_STATUS" == *"kernelworkerstatus.complete"* ]] ||
     [[ "$LOWER_STATUS" == *'status "complete"'* ]]; then
    TRAINING_COMPLETE=1
    break
  fi

  if [[ "$LOWER_STATUS" == *"kernelworkerstatus.error"* ]] ||
     [[ "$LOWER_STATUS" == *"kernelworkerstatus.cancel"* ]] ||
     [[ "$LOWER_STATUS" == *'status "error"'* ]] ||
     [[ "$LOWER_STATUS" == *'status "cancelled"'* ]]; then
    echo "Kaggle training failed."
    kaggle kernels output "$KERNEL" -p work/out || true
    exit 1
  fi

  sleep 30
done

if [[ "$TRAINING_COMPLETE" -ne 1 ]]; then
  echo "Kaggle is still queued or running after 12 hours."
  echo "No deployment will be attempted."
  echo "Ending this build without failure."
  exit 0
fi

echo "== 4. Download and validate training results"

kaggle kernels output "$KERNEL" -p work/out

test -s work/out/model.pt
test -s work/out/metrics.json

RUN_ID=$(jq -r '.run_id' work/out/metrics.json)
NEW=$(jq -er '.accuracy | numbers' work/out/metrics.json)

if [[ "$RUN_ID" != "$BUILD_NUMBER" ]]; then
  echo "Stale Kaggle output. Expected run $BUILD_NUMBER, got $RUN_ID."
  exit 1
fi

echo "New model accuracy: $NEW"

echo "== 5. Compare against currently running application"

OLD_JSON=$(curl -sf --max-time 30 "$APP_URL/accuracy") || {
  echo "Current application is unavailable. Cannot compare accuracy."
  exit 1
}

OLD=$(jq -er '.accuracy | numbers' <<< "$OLD_JSON")

echo "Current accuracy: $OLD"
echo "New accuracy: $NEW"

if ! awk -v n="$NEW" -v o="$OLD" 'BEGIN { exit !(n > o) }'; then
  echo "model rejected"
  exit 0
fi

echo "New model is better. Preparing deployment."

echo "== 6. Build and push Docker images"

cp work/out/model.pt model/
cp work/out/metrics.json model/

docker build \
  -t "$IMAGE:latest" \
  -t "$IMAGE:build-$BUILD_NUMBER" \
  .

echo "$DH_TOKEN" | docker login \
  -u "$DH_USER" \
  --password-stdin

docker push "$IMAGE:build-$BUILD_NUMBER"
docker push "$IMAGE:latest"

echo "== 7. Deploy with rollback protection"

docker inspect food101 >/dev/null 2>&1 || {
  echo "Existing food101 container not found."
  exit 1
}

BACKUP="food101-previous-$BUILD_NUMBER"

docker rm -f "$BACKUP" >/dev/null 2>&1 || true

docker stop food101
docker rename food101 "$BACKUP"

docker run -d \
  --name food101 \
  --restart always \
  -p 8000:8000 \
  "$IMAGE:build-$BUILD_NUMBER"

HEALTHY=0

for _ in $(seq 30); do
  sleep 4

  RESPONSE=$(curl -sf --max-time 10 "$APP_URL/accuracy" || true)

  if [[ -n "$RESPONSE" ]]; then
    VERSION=$(jq -r '.model_version // empty' <<< "$RESPONSE")

    if [[ "$VERSION" == "build-$BUILD_NUMBER" ]]; then
      HEALTHY=1
      break
    fi
  fi
done

if [[ "$HEALTHY" -ne 1 ]]; then
  echo "New deployment failed its health check."
  exit 1
fi

echo "New application is healthy."

echo "== 8. Upload the successfully deployed checkpoint"

cp work/out/model.pt work/ckpt/
cp work/out/metrics.json work/ckpt/
touch "work/ckpt/run_$BUILD_NUMBER.txt"

dataset_meta work/ckpt "$CKPT_DS"

kaggle datasets version \
  -p work/ckpt \
  -m "Build $BUILD_NUMBER checkpoint, accuracy $NEW"

CHECKPOINT_READY=0

for _ in $(seq 60); do
  sleep 10

  STATUS=$(kaggle datasets status "$CKPT_DS" 2>&1 || true)
  FILES=$(kaggle datasets files "$CKPT_DS" 2>&1 || true)

  echo "Checkpoint status: $STATUS"

  if [[ "${STATUS,,}" == *ready* ]] &&
     [[ "$FILES" == *"run_$BUILD_NUMBER.txt"* ]]; then
    CHECKPOINT_READY=1
    break
  fi
done

if [[ "$CHECKPOINT_READY" -ne 1 ]]; then
  echo "Checkpoint upload failed verification."
  exit 1
fi

echo "== 9. Finalize deployment"

DEPLOYMENT_COMMITTED=1

docker rm -f "$BACKUP"
BACKUP=""

docker image prune -f

echo "model deployed"
echo "Build: $BUILD_NUMBER"
echo "Accuracy: $NEW"
