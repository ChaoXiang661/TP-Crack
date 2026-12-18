"""Frozen CLIP with real ViT-B/32 geometry; offline mode has RANDOM weights."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from transformers import CLIPConfig, CLIPModel, CLIPTokenizerFast

class FrozenCLIP(nn.Module):
    def __init__(self, config, records):
        super().__init__()
        self.offline_random = config["offline_random"]
        if self.offline_random:
            # Fixed seed isolates synthetic-backbone initialization from training seed.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1729)
                clip_config=CLIPConfig()
                clip_config._attn_implementation="eager"
                clip_config.vision_config._attn_implementation="eager"
                clip_config.text_config._attn_implementation="eager"
                self.clip = CLIPModel(clip_config)
            # Byte-based toy tokenization ONLY for offline shape/gradient tests.
            ids = torch.zeros(len(records), 77, dtype=torch.long)
            ids[:,0] = 49406
            for i,r in enumerate(records):
                tokens = [256+b for b in r["text"].encode("utf-8")][:75]
                ids[i,1:1+len(tokens)] = torch.tensor(tokens)
                ids[i,1+len(tokens)] = 49407
            mask = ids.ne(0).long()
        else:
            self.clip = CLIPModel.from_pretrained(config["clip_id"], local_files_only=config["local_files_only"], attn_implementation="eager")
            tokenizer = CLIPTokenizerFast.from_pretrained(config["clip_id"], local_files_only=config["local_files_only"])
            tokens = tokenizer([r["text"] for r in records], padding="max_length", truncation=True, max_length=77, return_tensors="pt")
            ids, mask = tokens["input_ids"], tokens["attention_mask"]
        self.clip.requires_grad_(False)
        self.clip.eval()
        with torch.no_grad():
            z = torch.cat([self.clip.get_text_features(input_ids=a, attention_mask=b) for a,b in zip(ids.split(12), mask.split(12))])
        self.register_buffer("embeddings", F.normalize(z.float(),dim=-1))
        self.register_buffer("mean", torch.tensor([.48145466,.4578275,.40821073]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor([.26862954,.26130258,.27577711]).view(1,3,1,1))
        self.patch_dim = self.clip.config.vision_config.hidden_size
        self.text_dim = self.clip.config.projection_dim
        # Checkpoints omit frozen weights, so verify their actual identity on reload.
        digest=hashlib.sha256()
        for name,tensor in self.clip.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        digest.update(self.embeddings.cpu().numpy().tobytes())
        self.fingerprint=digest.hexdigest()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, rgb):
        if rgb.shape[-2] % 32 or rgb.shape[-1] % 32:
            raise ValueError("Image dimensions must be multiples of CLIP patch size 32")
        out = self.clip.vision_model(pixel_values=(rgb-self.mean)/self.std, interpolate_pos_encoding=True, return_dict=True)
        global_feature = F.normalize(self.clip.visual_projection(out.pooler_output), dim=-1)
        # Reconstruction: use final hidden patch states, without CLS and before projection.
        return global_feature, out.last_hidden_state[:,1:], (rgb.shape[-2]//32, rgb.shape[-1]//32)
