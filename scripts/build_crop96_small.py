"""Downsample the ViT's crop96 cache (N,2,224,224 uint8; 960 m centred on the ship) back to native 96x96 px (10 m/px)
so the small cutout CNN can be trained on exactly the view the full-crop ViT sees. -> chip_cache/crop96_96.npy (uint8)"""
import numpy as np, torch, torch.nn.functional as F
src = np.load('/Volumes/Machine Learning/chip_cache/clip_crop96.npy', mmap_mode='r')
out = np.lib.format.open_memmap('/Volumes/Machine Learning/chip_cache/crop96_96.npy', 'w+', np.uint8, (len(src), 2, 96, 96))
for s in range(0, len(src), 4096):
    x = torch.from_numpy(np.asarray(src[s:s + 4096])).float()
    out[s:s + len(x)] = F.interpolate(x, size=(96, 96), mode='area').round().clamp(0, 255).byte().numpy()
    if s % 40960 == 0: print(s, flush=True)
out.flush(); print('done', len(src))
