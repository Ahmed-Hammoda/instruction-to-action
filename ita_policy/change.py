"""Random changes of the training pictures, so the policy cannot remember them by heart."""
import torch
import torch.nn.functional as F


def colours(x, g=None):
    """Random brightness, contrast and colour strength for each picture. g: random generator."""
    x = x.float()
    b, c, s = (1 + (torch.rand(3, len(x), 1, 1, 1, device=x.device, generator=g) - 0.5) * 0.5).unbind(0)
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * s
    mid = x.mean((1, 2, 3), keepdim=True)
    return ((mid + (x - mid) * c) * b).clamp(0, 255)


def shift_and_zoom(x, K, g=None, zoom=0.1, shift=0.06, unchanged=0.25):
    """Moves and scales each picture and changes the lens numbers K in the same way.

    So every point still belongs to the same direction in the room, and the positions to learn stay right.
    x (B, 3, H, W), K (B, 3, 3) -> the same shapes
    """
    B, (h, w) = len(x), x.shape[-2:]
    r = torch.rand(4, B, device=x.device, generator=g)
    on = (r[3] >= unchanged).float()
    z = 1 + (2 * r[0] - 1) * zoom * on
    dx, dy = (2 * r[1] - 1) * shift * w * on, (2 * r[2] - 1) * shift * h * on
    # new pixel = z * (old pixel - centre) + centre + shift
    move = torch.zeros(B, 2, 3, device=x.device)
    move[:, 0, 0], move[:, 1, 1] = 1 / z, 1 / z
    move[:, 0, 2], move[:, 1, 2] = -dx / z * 2 / w, -dy / z * 2 / h
    new = F.grid_sample(x.float(), F.affine_grid(move, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = torch.where(on[:, None, None, None] > 0, new, x.float())
    K = K.clone()
    K[:, 0, 0], K[:, 1, 1] = K[:, 0, 0] * z, K[:, 1, 1] * z
    K[:, 0, 2] = z * (K[:, 0, 2] - w / 2) + w / 2 + dx
    K[:, 1, 2] = z * (K[:, 1, 2] - h / 2) + h / 2 + dy
    return x, K


def loose_camera(pos, rot, g=None, cm=0.5, degrees=0.5):
    """The place of the fixed camera as somebody would measure it on a real table: a little wrong. pos (B, 3), rot (B, 3, 3)."""
    n = torch.randn(2, len(pos), 3, device=pos.device, generator=g)
    w = n[1] * (degrees / 57.3)
    turn = torch.linalg.matrix_exp(torch.stack([torch.stack([0 * w[:, 0], -w[:, 2], w[:, 1]], -1), torch.stack([w[:, 2], 0 * w[:, 0], -w[:, 0]], -1),
                                                torch.stack([-w[:, 1], w[:, 0], 0 * w[:, 0]], -1)], 1).float())
    return pos + n[0] * cm / 100, turn @ rot


def change(pictures, K, g=None):
    """What training uses."""
    return shift_and_zoom(colours(pictures, g), K, g)
