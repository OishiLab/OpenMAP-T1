# Running OpenMAP-T1 with Docker

**Languages**: English | [日本語](../ja/docker.md) | [中文](../zh/docker.md)

## Installation

Build the image from the [develop branch](https://github.com/OishiLab/OpenMAP-T1/tree/develop) in the repository root.

```bash
git clone --branch develop https://github.com/OishiLab/OpenMAP-T1.git
cd OpenMAP-T1
```

The Docker image is based on `python:3.13.18-slim` and installs dependencies from `requirements_for_docker.txt`, which is exported from `uv.lock`. To regenerate it after dependency updates, run:
```
uv export --no-hashes --no-emit-project --no-dev --extra thickness -o requirements_for_docker.txt
```

1. Build the Docker Image

In summary, this command creates a Docker image named "openmap-t1" based on the Dockerfile and files in your current directory.
```bash
docker build -t openmap-t1 .
```
* `docker build`: This command builds a Docker image using the instructions provided in the Dockerfile.
* `-t openmap-t1`: The `-t` flag tags the image with the name "openmap-t1". This makes it easier to refer to later.
* `.`: The dot represents the build context, which means Docker will look for the Dockerfile and other necessary files in the current directory.

2. Run the Docker Container
```bash
docker run --rm -it -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```
* `docker run`: This starts a new container from a Docker image.
* `--rm`: Automatically removes the container when it stops running, keeping your system clean by not leaving behind stopped containers.

* `-it`
Combines two options:
   * `-i` keeps STDIN open (interactive mode).
   * `-t` allocates a pseudo-TTY (allows terminal-like interaction).

Together, these options let you interact with the container through your terminal if needed.

* `-v "$(pwd):/app"`: Mounts your current working directory (the result of `$(pwd)`) into the `/app` directory inside the container. This means:
   * Any files in your current folder are available inside the container under `/app`.
   * Any changes made inside the container (like output files) will be reflected on your host system.

* `openmap-t1`: This is the name of the Docker image from which the container is created. It should have been built previously using a command like `docker build -t openmap-t1 .`.

* `-i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER`
These are the command-line arguments passed to the application running inside the container:
   * `-i INPUT_FOLDER`: Specifies the input folder path.
   * `-o OUTPUT_FOLDER`: Specifies the output folder path.
   * `-m MODEL_FOLDER`: Specifies the model folder path.

  Replace `INPUT_FOLDER`, `OUTPUT_FOLDER`, and `MODEL_FOLDER` with the appropriate directory names or paths that exist within the mounted `/app` directory (for example, `input`, `output`, and `model`).

## Using GPU in Docker
On **Linux or Windows (WSL2) with an NVIDIA GPU**, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) before using GPU inside Docker. Without `--gpus`, the container typically falls back to CPU even on a GPU host.

Example with GPU:

```bash
docker run --rm -it --gpus all -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

The same idea in Docker (for example, host GPU 1):

```bash
docker run --rm -it --gpus '"device=1"' -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

On **macOS**, Docker runs in a Linux VM and cannot use the host Apple Silicon GPU (MPS). Use a native install (`uv` or `pip`) on Mac for MPS acceleration, or run Docker on CPU.

## Cortical thickness (`--thickness`)
The Docker image includes ANTsPy (`antspyx`), so `--thickness` works in Docker as well. `requirements_for_docker.txt` is exported with `--extra thickness`.

## Other options

Every option of `src/parcellation.py` can be added after the image name, for example:

```bash
docker run --rm -it --gpus all -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-skull-stripping
```

See [All Commands](../../README.md#-all-commands) in the README for the list of options.
