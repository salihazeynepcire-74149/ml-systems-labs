# Miras AI - Proposal Amendment

Student: Saliha Zeynep Cire
Student ID: 74149
University: Vistula University

## Reason for Dataset Change

The original Roboflow dataset could not be
downloaded successfully.

## New Dataset

Turkiye Tarihi Yerler (TTY-20)

https://huggingface.co/datasets/KeremTT/turkiye-tarihi-yerler-tty20

- Total images: 4755
- Training images: 3328
- Validation images: 721
- Test images: 706
- Number of classes: 20

## Revised Scope

The model recognizes 20 specific landmarks
instead of broad cultural heritage categories.

The main cultural heritage objective remains
unchanged.

## Baseline Results

- Model: MobileNetV3-Small
- Test accuracy: 89.38%
- Macro F1: 0.8922
- Model size: 6.28 MB
- Mean CPU latency: 51.55 ms

## Future Work

- INT8 quantization
- ONNX export
- Streamlit interface
- Historical and cultural descriptions

The original proposal is preserved.
Approval of the revised dataset and scope
remains pending.
