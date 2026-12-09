# Miras AI - Data Card

## Student Information

- Student: Saliha Zeynep Cire
- Student ID: 74149
- University: Vistula University
- Project: AI-Based Cultural Heritage Recognition in Türkiye

## Dataset

- Name: Türkiye Tarihi Yerler (TTY-20)
- Publisher: KeremTT
- Platform: Hugging Face
- Original image source: Wikimedia Commons
- Task: Multi-class image classification
- Total images: 4,755
- Number of classes: 20

Source:
https://huggingface.co/datasets/KeremTT/turkiye-tarihi-yerler-tty20

## Dataset Distribution

| Split | Images |
|---|---:|
| Training | 3328 |
| Validation | 721 |
| Test | 706 |
| Total | 4755 |

The original dataset splits were preserved.

## Data Validation

- Valid images: 4755
- Invalid images: 0
- Exact duplicate groups: 0
- Cross-split exact duplicate groups: 0
- Conflicting label groups: 0

Images were checked for successful decoding,
valid dimensions, label ranges and exact pixel
duplicates using SHA-256 hashing.

No samples were removed during local validation.

## Data Preprocessing

- RGB conversion
- Input dimensions: 224 x 224
- ImageNet normalization
- Random seed: 42
- Batch size: 32

Training augmentation:

- Random resized crop
- Random horizontal flip
- Random rotation
- Color jitter

Validation and test preprocessing:

- Resize to 256
- Center crop to 224
- Tensor conversion
- Normalization

Augmentation is applied only to training images.

## License

The dataset compilation is CC BY-SA 4.0.
Individual images retain their original licenses.
See the source repository's meta.csv and ATIF.md
for image-level attribution.

Raw images are not included in the project archive.

## Limitations

- Recognition is limited to 20 known landmarks.
- Night photographs and unusual viewpoints may
  reduce classification accuracy.
- Unknown landmarks may be incorrectly assigned
  to one of the known classes.
- Local validation detects exact pixel duplicates,
  but does not independently exclude all near duplicates.
- The original download revision was not explicitly pinned.

## Validation Artifacts

- results/data_validation.json
- results/class_distribution.csv
- results/duplicate_details.json
- results/invalid_images.json
- results/preprocessing_config.json
- results/dataset_sha256.txt

