#!/usr/bin/env bash
cat > ~/.condarc <<'EOF'
channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
  - defaults
show_channel_urls: true
channel_priority: flexible
EOF

# 接受 main 频道条款
conda tos accept --override-channels \
  --channel https://repo.anaconda.com/pkgs/main

# 若也用到 r 包，再接受 r 频道
conda tos accept --override-channels \
  --channel https://repo.anaconda.com/pkgs/r