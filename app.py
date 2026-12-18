import os, tempfile, time
from pathlib import Path
import cv2, gradio as gr, numpy as np, torch
from PIL import Image
from model import UNet, preprocess, SIZE

import gdown

MODEL_PATH = "model.pth"
MODEL_ID = "1aCXs0B3kTViroKXaz2L6fdzpk9BsuAk0"

if not os.path.exists(MODEL_PATH):
    gdown.download(
        id=MODEL_ID,
        output=MODEL_PATH,
        quiet=False
    )

net = UNet()
net.load_state_dict(torch.load("model.pth", map_location="cpu"))
net.eval()



def overlay(state, alpha):
    if state is None: return None
    img, mask = state
    out = img.copy()
    out[mask > 0] = ((1-alpha)*img[mask > 0] + alpha*np.array([255, 0, 200])).astype(np.uint8)
    return out

def run(path, alpha):
    if not path: raise gr.Error("Upload a leaf photo or pick a sample.")
    if os.path.getsize(path) > 10_000_000: raise gr.Error("File is over 10 MB. Upload a smaller one.")
    with Image.open(path) as im:
        if im.format not in ("JPEG", "PNG"): raise gr.Error("Use a JPG or PNG image.")
        img = np.array(im.convert("RGB"))
    start = time.perf_counter()
    with torch.inference_mode():
        prob = torch.sigmoid(net(preprocess(img)[None]))[0, 0].numpy()
    ms = (time.perf_counter()-start)*1000
    # Post-processing: threshold, open, close, drop tiny components
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx((prob > .5).astype(np.uint8), cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 20]
    mask = np.isin(lab, keep).astype(np.uint8)*255
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    count, _, st, _ = cv2.connectedComponentsWithStats(mask)
    areas = st[1:, cv2.CC_STAT_AREA]
    text = (f"**Diseased area:** {100*(mask > 0).mean():.2f}% of the image\n\n"
            f"**Spots:** {count-1}\n\n**Largest spot:** {areas.max() if len(areas) else 0} pixels\n\n"
            f"**Inference time:** {ms:.0f} ms")
    png = os.path.join(tempfile.mkdtemp(), "mask.png"); cv2.imwrite(png, mask)
    state = (img, mask)
    return img, overlay(state, alpha), mask, text, png, state

with gr.Blocks(title="Leaf disease segmentation") as demo:
    gr.Markdown("# Leaf disease segmentation\nStudent demo. Not an agronomic diagnosis.")
    state = gr.State()
    inp = gr.Image(type="filepath", label="Leaf photo (JPG or PNG)")
    samples = sorted(str(p) for p in Path("samples").glob("*"))
    if samples: gr.Examples(samples, inp)
    btn = gr.Button("Find diseased areas", variant="primary")
    with gr.Row():
        orig = gr.Image(label="Original"); over = gr.Image(label="Overlay")
    alpha = gr.Slider(0, 1, .5, label="Overlay opacity")
    mask = gr.Image(label="Mask: white = diseased, black = everything else")
    info = gr.Markdown(); dl = gr.File(label="Download mask (PNG)")
    btn.click(run, [inp, alpha], [orig, over, mask, info, dl, state])
    alpha.change(overlay, [state, alpha], over)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
