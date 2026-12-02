![TinyRealm · Udgam Labs](./assets/banner.png)

**UDGAM LABS** · World model · 45M parameters, about 20 frames a second in your browser

# TinyRealm

TinyRealm-45M is a small world model: you steer, and it imagines the next frame. There is no game engine; every pixel
comes from the model. One 92.4 MB ONNX file holds four worlds (Red-Rock Canyon, Neon Skyway, Aurora Fjord and Volcanic
Trench) at 256 × 256 and runs on your own graphics chip inside Chrome or Edge, through WebGPU. This repository has a
ready-made web player, a Python example and the exact input and output spec, for anyone who wants to play with it,
embed it or build on it.

[Model card](https://huggingface.co/udgamlabs/TinyRealm-45M) · [Try it](https://huggingface.co/spaces/udgamlabs/TinyRealm-45M) · [udgamlabs.com](https://udgamlabs.com/models/tinyrealm)

<p align="center"><img src="assets/real_vs_model_neon.jpg" alt="Neon Skyway: six frames of the real 3D scene (top) and the same six frames as TinyRealm imagined them (bottom)" width="100%"></p>

<sub>Neon Skyway. Top: the real 3D scene used for training. Bottom: TinyRealm, from the same start and the same 128 key
presses. Frames 1, 16, 32, 64, 96 and 128 of a held-out flight.</sub>

## Get started

### Play it in your browser

```bash
git clone https://github.com/udgamlabs/tinyrealm && cd tinyrealm/web
python3 -m http.server 8000
```

Open http://localhost:8000 in Chrome or Edge on a desktop and press **Play it live** on a world. The model (92 MB) and the world's starting
memory (26 MB) download from Hugging Face once and stay in the browser's cache. Keys: **W S** climb and dive, **A D** or
the arrows turn, **Q E** slide, **Space** boost, **R** start again, **1–4** pick a world. Phones and browsers without
WebGPU can tap **Watch it fly** to see a recording of the model in each world.

To serve the model files yourself, put them in a folder and open the player with `?base=<that folder's URL>/`.

### In your own page (JavaScript)

```js
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/ort.webgpu.min.mjs'

const hf = 'https://huggingface.co/udgamlabs/TinyRealm-45M/resolve/main/'
const model = await ort.InferenceSession.create(hf + 'pocketworld_s1_4worlds_256_fp16.onnx', { executionProviders: ['webgpu'] })

// A world's starting memory: keys, then values (float16, each [12, 1, 8, 1040, 64]). b1 is Neon Skyway.
const kv = new Float16Array(await (await fetch(hf + 'seed_s1_b1_kv.f16')).arrayBuffer())
const dims = [12, 1, 8, 1040, 64], half = kv.length / 2
let k = new ort.Tensor('float16', kv.slice(0, half), dims)
let v = new ort.Tensor('float16', kv.slice(half), dims)

// One frame. The action is [steer, pitch, throttle, boost, strafe]: here, ahead and a little to the right.
const randn = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random())
const out = await model.run({
  noise: new ort.Tensor('float16', Float16Array.from({ length: 32 * 16 * 16 }, randn), [1, 32, 16, 16]),
  action: new ort.Tensor('float16', Float16Array.of(0.4, 0, 0.85, 0, 0), [1, 5]),
  k_cache: k, v_cache: v,
})
const rgb = await out.rgb.getData()  // 3 × 256 × 256 values, 0–255: draw it, then
k = out.next_k; v = out.next_v       // feed the memory back for the next frame
```

`Float16Array` needs a recent Chrome or Edge. `web/player.js` works with raw `Uint16Array` bits instead and also keeps
the memory on the GPU between frames, which is what makes about 20 frames a second possible.

### In Python (ONNX Runtime)

```bash
pip install -r examples/requirements.txt
python examples/run_frames.py --world 0 --frames 64 --out frames/
```

It downloads the model and the world's starting memory from Hugging Face, flies 64 frames with a gentle weaving
pattern (`--steer straight` flies straight) and saves `frames/frame_0000.png` onwards. `--local DIR` reads the files
from a folder instead. It runs on the CPU, or on whatever ONNX Runtime finds (CoreML on a Mac, CUDA with
`onnxruntime-gpu`).

## How it works

Each frame is one call to the model:

1. **You press a key.** The five numbers `[steer, pitch, throttle, boost, strafe]` go in as `action`.
2. **The model predicts.** A 44.9M-parameter causal transformer (12 layers, width 512, 8 heads) looks at the last 16
   frames, held as attention keys and values (`k_cache`, `v_cache`), and turns random noise into the next frame's
   compressed form (a 16 × 16 × 32 grid) in 3 rectified-flow steps.
3. **A tiny decoder paints it.** A 0.68M-parameter decoder turns the grid into a 256 × 256 picture (`rgb`).
4. **The memory moves on.** One more pass writes the new frame into the memory; the oldest frame drops out. Feed
   `next_k` and `next_v` back in and repeat.

| Name | Type | Shape | What it is |
|---|---|---|---|
| `noise` (in) | float16 | [1, 32, 16, 16] | Standard normal noise, new every frame |
| `action` (in) | float16 | [1, 5] | [steer, pitch, throttle, boost, strafe]. Steer, pitch and strafe in −1…1; boost 0 or 1; throttle 0.65–1 in training (the player holds 0.85) |
| `k_cache`, `v_cache` (in) | float16 | [12, 1, 8, 1040, 64] each | Keys and values of the last 16 frames (12 layers, 8 heads, 16 frames × 65 tokens, 64 dims) |
| `rgb` (out) | float16 | [1, 3, 256, 256] | The new frame, 0–255, channels first |
| `next_k`, `next_v` (out) | float16 | [12, 1, 8, 1040, 64] each | The updated memory |

Each world starts from a file of 16 real frames already run through the model: `seed_s1_b{0..3}_kv.f16`, raw
float16, the keys and then the values (25.6 MB each). `config.json` in the model repository lists all of this.

The model was trained on 620,800 frames (1,552 flights, with 48 more held out for testing) flown through four worlds we wrote ourselves as a PyTorch raymarcher (no
outside video, textures or assets), about 4 hours on one GPU. Details are in the
[model card](https://huggingface.co/udgamlabs/TinyRealm-45M#how-it-was-trained).

## Results

A separate checker model watches each pair of frames and guesses which keys were pressed. On 10 held-out flights per
world, 128 frames each [MEASURED, 1 Dec 2026]:

| World | TinyRealm | The real 3D scene | Shuffled keys |
|---|---:|---:|---:|
| Red-Rock Canyon | 90.9% | 94.2% | 45.0% |
| Neon Skyway | 91.2% | 93.9% | 44.1% |
| Aurora Fjord | 91.7% | 94.7% | 44.3% |
| Volcanic Trench | 91.2% | 94.3% | 45.0% |
| **All four** | **91.3%** | **94.3%** | **44.6%** |

TinyRealm reaches 96.8% of the checker's score on the real scenes, and 90.1% in frames 65–128 alone. Speed: about 20
frames a second in Chrome on a Mac mini (Apple M6); not yet measured on other machines. The comparison with other
world models is in the model card.

## Where it falls short

- **It only knows four worlds.** It can't make a new world from a sentence or a picture.
- **Soft details.** Pictures are 256 × 256 and come out painterly; thin lines and window grids blur, more so in Neon
  Skyway.
- **It drifts on long flights.** After a few seconds the path wanders from the real one, and colours can wash out;
  press R to start again.
- **Climbing and diving are followed less well than turning** (pitch read correctly 80–83% of the time, steering
  95–99%).
- **No game rules.** No score, no collisions, no goal: walls and rings are only what the model imagines.
- **Desktop browsers only.** It needs WebGPU in Chrome or Edge and about 118 MB of downloads to start.

## Licence

Apache-2.0 (see `LICENSE`), for the code here and for the model weights.

TinyRealm by Udgam Labs.

---

**About Udgam Labs.** Udgam Labs is an independent AI research lab. We work from first principles: before we build, we understand why things work, whether we are training a model, fine-tuning one or applying AI to a new problem. Udgam (उद्गम) is Sanskrit for origin. [udgamlabs.com](https://udgamlabs.com)
