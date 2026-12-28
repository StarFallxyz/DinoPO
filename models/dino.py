import os

import torch
import torch.nn as nn

torch.hub._validate_not_a_forked_repo=lambda a,b,c: True


def _load_dinov2(name):
    repo_path = os.environ.get("DINO_V2_REPO")
    if not repo_path:
        torch_home = os.environ.get("TORCH_HOME")
        if torch_home:
            candidate = os.path.join(
                torch_home, "hub", "facebookresearch_dinov2_main"
            )
            if os.path.isdir(candidate):
                repo_path = candidate
    if repo_path:
        return torch.hub.load(repo_path, name, source="local")
    return torch.hub.load("facebookresearch/dinov2", name)

class DinoV2Encoder(nn.Module):
    def __init__(self, name, feature_key):
        super().__init__()
        self.name = name
        self.base_model = _load_dinov2(name)
        self.feature_key = feature_key
        self.emb_dim = self.base_model.num_features
        if feature_key == "x_norm_patchtokens":
            self.latent_ndim = 2
        elif feature_key == "x_norm_clstoken":
            self.latent_ndim = 1
        else:
            raise ValueError(f"Invalid feature key: {feature_key}")

        self.patch_size = self.base_model.patch_size

    def forward(self, x):
        emb = self.base_model.forward_features(x)[self.feature_key]
        if self.latent_ndim == 1:
            emb = emb.unsqueeze(1) # dummy patch dim
        return emb
