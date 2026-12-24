# Docker で OpenMAP-T1 を実行する

**Languages**: [English](../en/docker.md) | 日本語 | [中文](../zh/docker.md)

## インストール

[develop ブランチ](https://github.com/OishiLab/OpenMAP-T1/tree/develop)のリポジトリ直下でイメージをビルドしてください。

```bash
git clone --branch develop https://github.com/OishiLab/OpenMAP-T1.git
cd OpenMAP-T1
```

Docker イメージは `python:3.13.18-slim` をベースとし、`uv.lock` からエクスポートした `requirements_for_docker.txt` を使用して依存関係をインストールします。依存関係を更新した場合は、次のコマンドで再生成できます：
```
uv export --no-hashes --no-emit-project --no-dev --extra thickness -o requirements_for_docker.txt
```

1. Dockerイメージのビルド

要約すると、このコマンドは `Dockerfile` と現在のディレクトリ内のファイルに基づいて "openmap-t1" という名前のDockerイメージを作成します。
```bash
docker build -t openmap-t1 .
```
* `docker build`: このコマンドは `Dockerfile` に記載された指示に従ってDockerイメージをビルドします。
* `-t openmap-t1`: `-t` フラグはイメージに "openmap-t1" という名前（タグ）を付けます。これにより後で参照しやすくなります。
* `.`: ドットはビルドコンテキストを表し、Dockerが `Dockerfile` やその他の必要なファイルを現在のディレクトリで探すことを意味します。

2. Dockerコンテナの実行
```bash
docker run --rm -it -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```
* `docker run`: Dockerイメージから新しいコンテナを開始します。
* `--rm`: 実行が停止したときに自動的にコンテナを削除し、停止したコンテナを残さないようにしてシステムをクリーンに保ちます。

* `-it`
2つのオプションを組み合わせています：
   * `-i` STDINを開いたままにします（インタラクティブモード）。
   * `-t` 疑似TTYを割り当てます（端末のような対話を可能にします）。

これらを合わせることで、必要に応じて端末を通じてコンテナと対話できるようになります。

* `-v "$(pwd):/app"`: 現在の作業ディレクトリ（`$(pwd)` の結果）をコンテナ内の `/app` ディレクトリにマウントします。これは以下のことを意味します：
   * 現在のフォルダ内のすべてのファイルがコンテナ内の `/app` で利用可能になります。
   * コンテナ内で行われた変更（出力ファイルなど）はホストシステムに反映されます。

* `openmap-t1`: コンテナの作成元となるDockerイメージの名前です。これは以前に `docker build -t openmap-t1 .` コマンドを使用してビルドされている必要があります。

* `-i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER`
これらはコンテナ内で実行されるアプリケーションに渡されるコマンドライン引数です：
   * `-i INPUT_FOLDER`: 入力フォルダのパスを指定します。
   * `-o OUTPUT_FOLDER`: 出力フォルダのパスを指定します。
   * `-m MODEL_FOLDER`: モデルフォルダのパスを指定します。

  `INPUT_FOLDER`、`OUTPUT_FOLDER`、および `MODEL_FOLDER` を、マウントされた `/app` ディレクトリ内に存在する適切なディレクトリ名またはパスに置き換えてください（例: `input`、`output`、`model`）。

## Docker での GPU の使用
**Linux または Windows（WSL2）+ NVIDIA GPU** で Docker 内の GPU を使うには、事前に [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) のインストールが必要です。`--gpus` を付けないと、GPU マシン上でもコンテナ内は CPU 落ちになることがあります。

GPU を使う例:

```bash
docker run --rm -it --gpus all -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

Docker でも同様に指定できます（例: ホストの GPU 1）:

```bash
docker run --rm -it --gpus '"device=1"' -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

**macOS** では Docker は Linux VM 上で動作するため、ホストの Apple Silicon GPU（MPS）は利用できません。Mac で MPS を使う場合はネイティブインストール（`uv` または `pip`）を、Docker は CPU 実行を想定してください。

## 皮質厚(`--thickness`)
Docker イメージには ANTsPy(`antspyx`)が含まれているので、Docker でも `--thickness` を使えます。`requirements_for_docker.txt` は `--extra thickness` 付きで書き出しています。

## その他のオプション

`src/parcellation.py` のオプションはすべて、イメージ名のあとに付けられます。例:

```bash
docker run --rm -it --gpus all -v "$(pwd):/app" openmap-t1 -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER --only-skull-stripping
```

オプションの一覧は README の [すべてのコマンド](README.md#-すべてのコマンド) を参照してください。
