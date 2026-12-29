# Which tree is this?

A neural network that tells eight trees apart from a photo, and shows which part of the photo made it decide. It runs in the browser.

[![The demo: a square moves over photos of trees. Eight leaves fill up with how sure the network is, and the photo keeps its colour only where there was evidence](demo/demo.gif)](https://mario-cu.github.io/tree-species-classifier/)

**[Open the demo](https://mario-cu.github.io/tree-species-classifier/)** and drag the square, or use a photo of your own. It stays on your device.

It knows almond, beech, birch, sweet chestnut, elm, eucalyptus, oak and pine.

## Try it

```bash
git clone https://github.com/Mario-Cu/tree-species-classifier
cd tree-species-classifier
make serve      # the demo, at http://localhost:8000
make evaluate   # fetches the test photos and measures the network, in a minute or two
```

Neither needs a GPU or PyTorch: the trained network is in the repository.

## How it works

```mermaid
flowchart LR
    I["iNaturalist<br>open data"] --> L["List of photos<br>free licences only"]
    L --> S["Split by<br>photographer"]
    S --> T["ResNet50<br>fine-tuned with fastai"]
    T --> V["Choose with the<br>validation photos"]
    V --> Q["ONNX<br>8-bit, 24 MB"]
    Q --> B["Browser"]
    S --> E["Test photos<br>used once"]
    Q --> E
```

- **Transfer learning.** The body is a ResNet50 that already knows ImageNet. First only the new last layer learns, then the whole network, with the early layers changing more slowly.
- **Growing pictures.** Training starts with small pictures and ends with larger ones: 160, 224 and 288 pixels. It is faster, and it works as a form of augmentation.
- **A map that is not a guess.** The last layer is linear and comes after an average, so the score of a species is exactly the average of a map of evidence. The demo draws that map, compared with the other species: no second method tries to explain the network afterwards.
- **Small enough to download.** With 8-bit weights the network goes from 94 MB to 24 MB, and an answer takes a fraction of a second.

## Results

**85.0 % of 622 test photos right** (95 % interval: 82.0 % to 87.6 %). In 91.8 % of them the right tree is one of the first two. This is the 8-bit network of the demo, measured on photos by people who took none of the training ones.

| | Right | Mistaken for |
|---|---:|---|
| Pine | 73 of 80 | birch 4, eucalyptus 1, chestnut 1 |
| Sweet chestnut | 72 of 80 | beech 5, oak 2, eucalyptus 1 |
| Birch | 71 of 80 | pine 3, oak 2, beech 2 |
| Eucalyptus | 69 of 80 | beech 3, almond 3, oak 2 |
| Oak | 69 of 80 | chestnut 4, birch 2, almond 2 |
| Almond | 52 of 62 | eucalyptus 2, elm 2, chestnut 2 |
| Beech | 65 of 80 | birch 5, pine 3, oak 3 |
| Elm | 58 of 80 | birch 10, chestnut 6, oak 2 |

<sub>"Mistaken for" lists the three most common mistakes.</sub>

I trained five recipes and picked one with 400 separate validation photos, before touching the test:

| Recipe | Training photos | Validation |
|---|---:|---:|
| Only the last layer learns | 2,391 | 68.5 % |
| Fine-tuning at 224 px | 2,391 | 79.0 % |
| Growing pictures, mixing pairs of photos (mixup) | 2,391 | 80.0 % |
| Growing pictures | 2,391 | 83.8 % |
| **Growing pictures, about twice the photos** | 4,491 | **86.0 %** |

### What these numbers do not prove

- **The percentages in the demo are not calibrated.** The network can be very sure and wrong: it gives 99 % to chestnut for one of the test oaks.
- **It cannot say "none of these".** Show it a palm and it will pick one of the eight.
- **Small differences between recipes may be luck.** Each one was trained once, and with 400 validation photos the uncertainty is about 4 points up or down.
- **The place may give the tree away.** Europe has too few free photos of almond and eucalyptus, so those come from all over the world. Part of what the network recognises could be the landscape.
- **"Oak" means the deciduous oaks** that Spanish calls *roble*, mostly *Quercus robur*. Holm oaks and cork oaks are not included.

## Where it comes from

This started as my coursework for a master's in computer engineering: eight species, 1,310 pictures scraped from Bing, and ResNet50, ResNet34 and AlexNet trained with fastai. That version got 83.5 % of its 200 test pictures right (95 % interval: 77.7 % to 88.0 %).

I kept the species, the method and the framework, and changed what I would not defend today:

| | Coursework | Now |
|---|---|---|
| Photos | 1,310 from a web search, licences unknown | 5,513 with free licences, listed one by one |
| Labels | The words of the search | Several people agree on each one |
| Split | At random | By photographer, so near copies never cross |
| Choosing the network | Looking at the test | Looking only at validation |

The coursework reported 84.5 %, but that network had been picked by its test score. The 83.5 % above is the one validation would have picked. The two test sets are different, so the old and new figures should not be compared: the coursework searched for things like "oak leaves close up", while people on iNaturalist photograph bark, seedlings and trees across a field.

## Train it again

```bash
make train      # downloads 5,513 photos (800 MB) and trains the five recipes
```

It took about two hours on four CPU cores. A GPU is used if there is one. `trees collect` rebuilds the list of photos from the iNaturalist export, which changes every month.

## Repository

```
data/      the list of photos and the published scores
demo/      the web demo (static files, with the network)
scripts/   demo photos, leaf drawings and GIF recorder
tests/     no photos needed
trees/     the Python package: data, training, evaluation, export
```

`make check` runs the linter and the tests. CI also downloads the test photos and fails if the accuracy is not the published one.

## Licence and credits

The code is MIT. The photos belong to the people who took them and are not in the repository, except the examples in the demo, which are cropped and credited there. [`data/photos.csv`](data/photos.csv) names the author and the licence (CC BY or CC0) of every photo used, 1,744 people in all, through [iNaturalist Open Data](https://github.com/inaturalist/inaturalist-open-data).

The ImageNet weights are the original ones by [He et al.](https://arxiv.org/abs/1512.03385) (MIT), as published by [Keras](https://keras.io/api/applications/resnet/). The demo uses [ONNX Runtime Web](https://onnxruntime.ai) (MIT) and the [Alegreya Sans](https://github.com/huertatipografica/Alegreya-Sans) typeface (SIL Open Font License).

Made by Mario Cobreros del Caz.
