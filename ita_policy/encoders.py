"""Ready-made encoders, not trained by us: pictures -> 80 points per camera, command -> one vector per word piece.

All vision encoders see 16 x 20 patches, so they can be compared fairly. Each 2 x 2 patches become one point
without losing detail: the four vectors are put behind each other.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = (8, 10)
VISION = {                       # name on Hugging Face, patch size, picture normalisation
    "dinov2": ("facebook/dinov2-base", 14, "imagenet"),
    "dinov3": ("facebook/dinov3-vitb16-pretrain-lvd1689m", 16, "imagenet"),      # needs a licence click there
    "siglip2": ("google/siglip2-base-patch16-256", 16, "half"),
}
TEXT = "google/siglip2-base-patch16-256"
VISION_WIDTH, TEXT_WIDTH = 4 * 768, 768
MEAN_STD = dict(imagenet=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), half=((0.5,) * 3, (0.5,) * 3))


class Eyes(nn.Module):
    """One or more vision encoders side by side. (B, 3, H, W) uint8 -> (B, 80, 3072 x number of encoders)."""

    def __init__(self, names=("dinov2",)):
        super().__init__()
        from transformers import AutoModel, SiglipVisionModel
        self.names = tuple(names)
        self.nets = nn.ModuleList()
        for i, n in enumerate(self.names):
            repo, _, norm = VISION[n]
            net = (SiglipVisionModel if n == "siglip2" else AutoModel).from_pretrained(repo)
            self.nets.append(net.eval().requires_grad_(False))
            for k, v in zip(("mean", "std"), MEAN_STD[norm]):
                self.register_buffer(f"{k}{i}", torch.tensor(v).view(3, 1, 1), persistent=False)

    def forward(self, pictures):
        rows, cols = 2 * GRID[0], 2 * GRID[1]
        x, out = pictures.float() / 255, []
        for i, (name, net) in enumerate(zip(self.names, self.nets)):
            p = VISION[name][1]
            y = F.interpolate(x, (rows * p, cols * p), mode="bilinear", antialias=True, align_corners=False)
            y = (y.clamp(0, 1) - getattr(self, f"mean{i}")) / getattr(self, f"std{i}")
            extra = {} if name == "dinov3" else dict(interpolate_pos_encoding=True)
            if name == "dinov2":
                extra = {}                                                     # does it by itself
            f = net(pixel_values=y, **extra).last_hidden_state[:, -rows * cols:]           # without the summary tokens
            f = f.unflatten(1, (rows, cols)).unfold(1, 2, 2).unfold(2, 2, 2)               # (B, 8, 10, 768, 2, 2)
            out.append(f.permute(0, 1, 2, 4, 5, 3).flatten(3).flatten(1, 2))
        return torch.cat(out, -1)


class Reader:
    """Commands -> (vectors, keep). The same few commands come back all the time, so results are remembered."""

    def __init__(self, device="cpu"):
        from transformers import AutoTokenizer, SiglipTextModel
        self.tok, self.device = AutoTokenizer.from_pretrained(TEXT), device
        self.net = SiglipTextModel.from_pretrained(TEXT).eval().requires_grad_(False).to(device)
        self.known = {}

    @torch.no_grad()
    def _read(self, text):
        ids = self.tok(text.lower(), padding="max_length", max_length=64, truncation=True, return_tensors="pt").input_ids
        n = len(self.tok(text.lower(), truncation=True, max_length=64).input_ids)
        r = self.net(input_ids=ids.to(self.device))
        return torch.cat([r.pooler_output, r.last_hidden_state[0, :n]]).float()            # summary first, then words

    def __call__(self, texts):
        for t in set(texts) - self.known.keys():
            self.known[t] = self._read(t)
        rows = [self.known[t] for t in texts]
        words = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        n = torch.tensor([len(r) for r in rows], device=self.device)
        return words, torch.arange(words.shape[1], device=self.device)[None] < n[:, None]
