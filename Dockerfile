# AgriSORT (ICRA 2024): tracking of table grapes with the authors' YOLOv5 weights.
#
# Get the authors' weights and data (1.6 GB, public Google Drive, no login):
#   python3 docker/fetch_data.py data
# Build:
#   docker build -t agrisort:demo .
# Run the demo (all four sequences, comparison with Table II of the paper):
#   docker run --rm -v "$PWD/data":/data:ro agrisort:demo
# Add --gpus all to run the detector on the GPU (same scores, faster).
# The same with the small changes of docker/patches: add -e PATCHES=all
# Also the official SORT, or SORT and Table III:
#   docker run --rm -v "$PWD/data":/data:ro agrisort:demo python docker/run_demo.py --sort   (or --all)
# Keep the tracker outputs: add  --user $(id -u):$(id -g) -v <out>:/out -e OUT_DIR=/out
FROM python:3.10-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# torch/torchvision: the versions of the authors' requirements.txt.
RUN pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cu116 \
      torch==1.13.1+cu116 torchvision==0.14.1+cu116 "numpy==1.23.5"

# The current requirements.txt has no version numbers; opencv, pandas, PyYAML,
# and scipy are the versions of its previous revisions (2f952c4 and before).
# ultralytics is from the week of the YOLOv5 commit below, which imports
# ultralytics.yolo (removed in later releases, including the 8.1.9 of 2f952c4).
# numpy 1.23 because torch 1.13 and TrackEval do not work with numpy 2.
RUN pip install --no-cache-dir "numpy==1.23.5" \
      opencv-python==4.7.0.72 pandas==2.0.2 PyYAML==6.0.1 scipy==1.12.0 \
      matplotlib==3.7.5 tqdm==4.66.1 ultralytics==8.0.109 thop==0.1.1.post2209072238 \
      seaborn==0.13.2 gitpython==3.1.43 psutil==5.9.8 requests==2.31.0 \
      Pillow==10.2.0 setuptools==69.5.1 filterpy==1.4.5 scikit-image==0.22.0

WORKDIR /opt/AgriSORT

# YOLOv5: the commit that the authors' own history records (b8fbcc5, gitlink).
RUN git clone https://github.com/ultralytics/yolov5 yolov5 \
 && git -C yolov5 checkout -q c3c130416323f3766d4abe95c2ff88bc9e2264dd \
# Third-party tools used only for the evaluation and the SORT baseline.
 && git clone https://github.com/JonathonLuiten/TrackEval /opt/TrackEval \
 && git -C /opt/TrackEval checkout -q 12c8791b303e0a0b50f753af204249e622d0281a \
 && git clone https://github.com/abewley/sort /opt/sort \
 && git -C /opt/sort checkout -q 2236dff5019565958b84df7d871d41cc1db58ac7

COPY agriSORT.py README.md requirements.txt ./
COPY tools ./tools
COPY tracker ./tracker
COPY docker ./docker

# The README's layout, so that "python3 agriSORT.py -v '' -s ..." also works.
RUN ln -s /data/Dataset Dataset \
 && mkdir "Detection Weights" \
 && ln -s /data/best.pt "Detection Weights/best.pt" \
 && useradd --create-home --uid 1000 demo \
 && chmod 1777 /home/demo \
 && install -d -m 1777 runs

ENV HOME=/home/demo \
    YOLOv5_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/home/demo \
    MPLCONFIGDIR=/home/demo/mpl \
    PYTHONUNBUFFERED=1
USER demo
CMD ["python", "docker/run_demo.py"]
