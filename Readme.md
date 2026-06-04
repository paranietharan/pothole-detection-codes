# Steps to run the pothole detection code

## Create a conda env
```bash
conda create -n pothole-detection python=3.11 -y
```

## Activate the env
```bash
conda activate pothole-detection
```

## Install the required packages
```bash
pip install -r requirements.txt
```

## Run the pothole detector
```bash
python pothole_detector.py --source 0
```