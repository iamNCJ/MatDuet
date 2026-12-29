FROM node:22-bookworm-slim AS agent_clis
RUN npm install -g @anthropic-ai/claude-code@2.1.296 @openai/codex@0.171.0 \
    && claude --version && codex --version

FROM python:3.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsm6 libxext6 libxrender1 libxi6 libxxf86vm1 libxfixes3 libxkbcommon0 \
    libgl1 libegl1 libgomp1 ca-certificates curl ffmpeg git procps ripgrep \
    && rm -rf /var/lib/apt/lists/*

COPY --from=agent_clis /usr/local/ /usr/local/
RUN claude --version && codex --version
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.12.1 torchvision==0.27.1
RUN pip install bpy==5.2.0 lpips numpy pillow \
    && python -c "from torchvision.models import vgg19, VGG19_Weights; vgg19(weights=VGG19_Weights.IMAGENET1K_V1)" \
    && python -c "import lpips; lpips.LPIPS(net='alex')"
COPY .deps/diff-bpy /opt/diff-bpy
ENV PYTHONPATH=/opt/diff-bpy \
    LD_LIBRARY_PATH=/usr/local/lib/python3.13/site-packages/bpy/lib \
    MA_TOOLS=/task/agentcode/tools
COPY runtime /task/agentcode
RUN python -c "import bpy; from diff_bpy.trace import trace_code; from diff_bpy.engine import execute"
WORKDIR /task
