# 使用 Docker 运行 OpenMAP-T1

**Languages**: [English](../en/docker.md) | [日本語](../ja/docker.md) | 中文

## 安装

请在 [develop 分支](https://github.com/OishiLab/OpenMAP-T1/tree/develop)的仓库根目录中构建镜像。

```bash
git clone --branch develop https://github.com/OishiLab/OpenMAP-T1.git
cd OpenMAP-T1
```

Docker 镜像基于 `python:3.13.18-slim`，使用从 `uv.lock` 导出的 `requirements_for_docker.txt` 安装依赖。更新依赖后可运行：
```
uv export --no-hashes --no-emit-project --no-dev --extra thickness -o requirements_for_docker.txt
```

1. 构建 Docker 镜像

该命令会根据当前目录中的 `Dockerfile` 及文件创建名为 `openmap-t1` 的镜像。
```bash
docker build -t openmap-t1 .
```
* `docker build`：根据 `Dockerfile` 中的说明构建镜像。
* `-t openmap-t1`：为镜像指定名称标签，便于后续引用。
* `.`：构建上下文为当前目录。

2. 运行 Docker 容器
```bash
docker run --rm -it -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```
* `docker run`：从镜像启动新容器。
* `--rm`：容器停止后自动删除，避免残留已停止的容器。
* `-it`：组合选项，`-i` 保持标准输入打开，`-t` 分配伪终端，便于交互。
* `-v "$(pwd):/app"`：将当前目录挂载到容器内的 `/app`，主机与容器可共享文件。
* `openmap-t1`：镜像名称，需先通过 `docker build -t openmap-t1 .` 构建。
* `-i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER`：传递给应用程序的参数。请将 `INPUT_FOLDER`、`OUTPUT_FOLDER` 和 `MODEL_FOLDER` 替换为挂载目录 `/app` 下存在的路径（例如 `input`、`output`、`model`）。

## 在 Docker 中使用 GPU
在 **Linux 或 Windows（WSL2）+ NVIDIA GPU** 上于 Docker 内使用 GPU 前，需先安装 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。若不添加 `--gpus`，即使在 GPU 主机上容器内也常回落为 CPU。

使用 GPU 的示例：

```bash
docker run --rm -it --gpus all -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

Docker 中也可同样指定（例如主机 GPU 1）：

```bash
docker run --rm -it --gpus '"device=1"' -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

在 **macOS** 上，Docker 运行于 Linux 虚拟机，无法使用主机 Apple Silicon GPU（MPS）。Mac 上若需 MPS 加速请使用原生安装（`uv` 或 `pip`）；Docker 请按 CPU 运行考虑。

## 皮质厚度（`--thickness`）
Docker 镜像已包含 ANTsPy（`antspyx`），因此在 Docker 中也可以使用 `--thickness`。`requirements_for_docker.txt` 使用 `--extra thickness` 导出。

## 其他选项

`src/parcellation.py` 的所有选项都可以加在镜像名之后，例如：

```bash
docker run --rm -it --gpus all -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-skull-stripping
```

选项列表请参见 README 的[所有命令](README.md#-所有命令)。
