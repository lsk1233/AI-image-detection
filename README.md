# AI-Generated Image Detection

[한국어 README](README.ko.md)

Classifying real photographs against AI-generated images with CNNs, plus two experiments on
what happens when the images are degraded or viewed in the frequency domain.

![dataset samples and their FFT spectra](docs/samples.png)

## What's in this repo

| Path | Description |
| --- | --- |
| `detection_Resnet.ipynb` | ResNet-18 (ImageNet-pretrained) classifier — feature extraction and fine-tuning |
| `detection_VGGnet .ipynb` | VGG implemented from scratch in PyTorch and trained on the same split |
| `이미지스팩트럼변환.ipynb` | FFT magnitude-spectrum visualisation; the low-frequency centre can be emphasised to expose generator artefacts |
| `화질저하.ipynb` | Builds a degraded copy of the dataset (resized to 256 px wide, JPEG quality 20) |
| `image_data/train/{real,generate}` | Training images — 64 real, 126 generated (stored **after** the frequency transform) |
| `image_data/test/{real,generative}` | Test images — 36 real, 84 generated |

## Method

**ResNet-18 branch** — torchvision's pretrained `resnet18`; the backbone can be frozen for
feature extraction or unfrozen for full fine-tuning, with Adam on the classifier head and
cross-entropy loss, 13 epochs. Augmentation: resize 256 → `RandomResizedCrop(224)` →
horizontal flip.

**VGG branch** — a VGG network written out layer by layer (conv stack → adaptive average
pool → 4096-d classifier), trained with Adam (`lr = 3e-5`) for 20 epochs, tracking loss and
accuracy per epoch on train and validation splits.

> **Note on the data** — the images in `image_data/` are not raw photographs: they have already
> been through the frequency filter above, which is why they look like edge maps. Files prefixed
> `low_` additionally went through the JPEG degradation step.

**Degradation study** — generated images often carry subtle high-frequency fingerprints.
`화질저하.ipynb` compresses every image (JPEG quality 20, 256 px wide) so the classifiers can be
re-tested on low-quality inputs, closer to what is actually shared online. The `low_*`
filenames in `image_data/test` come from this step.

**Frequency study** — `이미지스팩트럼변환.ipynb` takes a 2-D FFT of each image, shifts the
spectrum to the centre, and plots its magnitude, so that the periodic artefacts left by
generative models can be inspected directly.

## Design notes — why it is built this way

- **Two backbones on purpose.** The dataset is small (190 training images), so a pretrained
  ResNet-18 is the realistic baseline. The hand-written VGG trained from scratch is the control:
  comparing them shows how much of the performance comes from ImageNet features rather than from
  this dataset.
- **Train on frequency-filtered images.** Real and generated samples differ in content
  (buildings vs. animals), so a network fed raw photographs can score well by learning the subject
  instead of the fingerprint. Filtering out the low-frequency content pushes the model towards the
  periodic artefacts that generators leave behind.
- **Degrade the data on purpose.** Images that circulate online are resized and recompressed, and
  that is exactly the step that destroys high-frequency fingerprints. A detector that only works on
  pristine files is of no practical use, so a JPEG-quality-20 copy of the dataset was built to test
  the harder case.
- **Low learning rate for the scratch VGG.** `3e-5` with Adam; anything larger made the loss
  diverge on a dataset this small.

### Known limitations

- Fewer than 200 training images, and the two classes are not content-matched, so some shortcut
  learning is likely. A larger set with the same subjects in both classes would be the next step.
- Only two generator families are represented, so generalisation to unseen generators is untested.

## Running it

The notebooks were written for Google Colab (they mount Google Drive at the top). To run
locally, point `data_path` at `image_data/` and install:

```bash
pip install torch torchvision opencv-python pillow numpy matplotlib
```

---

Part of my portfolio: [lsk1233.github.io](https://lsk1233.github.io)
