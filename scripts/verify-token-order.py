"""Independently replay the first moderate clip on CPU and check patch indexing."""
import argparse
import hashlib
from pathlib import Path

import av
import numpy as np
import torch
from transformers import AutoModel, AutoVideoProcessor

from cv_final_project.video.encoder import MODEL_ID, MODEL_REVISION


@torch.inference_mode()
def verify(video, cache, device, batch):
    torch.set_num_threads(2)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(device).eval()
    processor = AutoVideoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    with av.open(str(video)) as container:
        frames = container.decode(video=0)
        rgb = np.stack([next(frames).to_ndarray(format="rgb24") for _ in range(16*batch)])
    inputs = processor(videos=[torch.from_numpy(x).permute(0,3,1,2).contiguous() for x in np.split(rgb,batch)],
                       return_tensors="pt", do_sample_frames=False)
    pixels = inputs["pixel_values_videos"]
    print("weights", next(model.parameters()).dtype, "processor", pixels.device,
          hashlib.sha256(pixels[0].cpu().numpy().tobytes()).hexdigest(), flush=True)
    inputs = {k:v.to(device) for k,v in inputs.items()}
    patches = next(m for m in model.modules() if type(m).__name__ == "VJEPA2PatchEmbeddings3D")
    checked = []

    def order(module, args, output):
        projected = module.proj(args[0])
        assert projected.shape == (batch,1024,8,16,16)
        # Independent explicit index mapping, including all row and tubelet boundaries.
        k = torch.arange(2048, device=device)
        expected = projected[0, :, k//256, (k//16)%16, k%16].T
        torch.testing.assert_close(output[0], expected, rtol=0, atol=0)
        checked.append(True)

    handle = patches.register_forward_hook(order)
    reference = model(**inputs, skip_predictor=True).last_hidden_state[0].float().cpu().numpy()
    handle.remove()
    assert checked == [True]
    stored = np.load(cache, mmap_mode="r")[0].astype(np.float32)
    error = np.linalg.norm(reference-stored, axis=1)/np.linalg.norm(reference, axis=1)
    print("FP16 exact",np.array_equal(reference.astype(np.float16),stored),"pooled relative",np.linalg.norm(reference.mean(0)-stored.mean(0))/np.linalg.norm(reference.mean(0)))
    print("max per-token relative L2", error.max(), "mean", error.mean())
    if not error.max() < .001:
        raise ValueError("independent replay mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--batch",type=int,default=1)
    args = parser.parse_args()
    verify(args.video, args.cache, args.device, args.batch)
