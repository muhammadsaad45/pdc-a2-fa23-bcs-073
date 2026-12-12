# pdc-a2-fa23-bcs-073

Food-101 classifier (ResNet-50): 2-GPU training on Kaggle, FastAPI in Docker,
automatic retrain and redeploy with Jenkins.

    push data/*.csv -> GitHub webhook -> Jenkins -> Kaggle dataset + T4 x2 retrain
      -> accuracy gate -> Docker Hub -> container on the VM

- `split.py`, `config/` : per-student split
- `kaggle/` : training script and kernel metadata
- `app/`, `Dockerfile` : REST API (`GET /accuracy`, `POST /predict`)
- `jenkins_build.sh` : the Freestyle "Execute shell" step
- `data/` : incoming batches
