# Example controller image for a leaderboard submission (docs/evaluation/leaderboard.md).
# It packages examples/clients/hold_pose.py behind the required entry point:
#   controller --socket <path> --case <case_id> --method <name>
# Build from the repository root:
#   docker build -f examples/submission/Dockerfile -t hold-pose-controller .
# A real method installs its own environment and code here; checkpoints are either copied in or
# mounted read-only at /artifacts by the evaluation script.
ARG BASE=python:3.11-slim
FROM ${BASE}

COPY examples/clients/hold_pose.py /opt/controller/hold_pose.py
RUN printf '#!/bin/sh\nexec python3 /opt/controller/hold_pose.py "$@"\n' > /usr/local/bin/controller \
    && chmod 755 /usr/local/bin/controller
