import torch
import torch.nn as nn
import torch.nn.functional as F

class FeaturePreprocessor(nn.Module):
    def __init__(self, node_feat_dim, edge_feat_dim, embed_dim):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, node_feat, real_edge_attrs):
        node_embed = self.node_encoder(node_feat.squeeze(0)).unsqueeze(0)  # [1, N, D]
        edge_embed = self.edge_encoder(real_edge_attrs.squeeze(0)).unsqueeze(0)  # [1, E, D]
        return node_embed, edge_embed

class VirtualEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.qkv = nn.Linear(embed_dim, 3*embed_dim)
        self.edge_weight_net = nn.Sequential(
            nn.Linear(2*embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1)
        )
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 2*embed_dim),
            nn.GELU(),
            nn.Linear(2*embed_dim, embed_dim)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, virtual_edge_index):
        x = x.squeeze(0)  # [N, D]
        src, dst = virtual_edge_index
        
        # Project to Q/K/V
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.view(-1, self.num_heads, self.head_dim), qkv)
        
        # Compute edge weights (Eq.7)
        edge_feat = torch.cat([x[src], x[dst]], dim=-1)
        beta = self.edge_weight_net(edge_feat)  # [E, 1]
        
        # Compute attention scores
        attn_scores = (q[src] * k[dst]).sum(-1) / self.head_dim**0.5  # [E, H]
        attn_scores = attn_scores + beta
        attn = F.softmax(attn_scores, dim=0)  # [E, H]
        
        # Aggregate messages
        messages = (attn.unsqueeze(-1) * v[dst])  # [E, H, d]
        messages = messages.view(-1, self.embed_dim)  # [E, D]
        out = torch.zeros_like(x)
        out.index_add_(0, src, messages)  # [N, D]
        
        # FFN + residual
        out = self.norm(x + self.ffn(out)).unsqueeze(0)  # [1, N, D]
        return out

class RealEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, edge_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.qkv = nn.Linear(embed_dim, 3*embed_dim)
        self.edge_proj = nn.Linear(edge_dim, num_heads)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 2*embed_dim),
            nn.GELU(),
            nn.Linear(2*embed_dim, embed_dim)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, real_edge_index, edge_attrs):
        x = x.squeeze(0)  # [N, D]
        src, dst = real_edge_index
        
        # Project to Q/K/V
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.view(-1, self.num_heads, self.head_dim), qkv)
        
        # Edge projections (sum over P in Eq.9)
        edge_scores = self.edge_proj(edge_attrs.squeeze(0))  # [E, H]
        
        # Compute attention scores
        attn_scores = (q[src] * k[dst]).sum(-1) / self.head_dim**0.5  # [E, H]
        attn_scores = attn_scores + edge_scores
        attn = F.softmax(attn_scores, dim=0)  # [E, H]
        
        # Aggregate messages
        messages = (attn.unsqueeze(-1) * v[dst])  # [E, H, d]
        messages = messages.view(-1, self.embed_dim)  # [E, D]
        out = torch.zeros_like(x)
        out.index_add_(0, src, messages)  # [N, D]
        
        # FFN + residual
        out = self.norm(x + self.ffn(out)).unsqueeze(0)  # [1, N, D]
        return out

class HetGAT(nn.Module):
    def __init__(self, node_feat_dim, edge_feat_dim, embed_dim=64, num_heads=8):
        super().__init__()
        self.preprocessor = FeaturePreprocessor(node_feat_dim, edge_feat_dim, embed_dim)
        
        self.v_encoders = nn.ModuleList([
            VirtualEncoderLayer(embed_dim, num_heads)
            for _ in range(2)
        ])
        
        # Используем embed_dim вместо edge_feat_dim
        self.r_encoders = nn.ModuleList([
            RealEncoderLayer(embed_dim, num_heads, edge_dim=embed_dim)  # Третий аргумент
            for _ in range(2)
        ])
        
        self.predictor = nn.Sequential(
            nn.Linear(2*embed_dim + edge_feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1)
        )

    def forward(self, node_feat, real_edge_index, virtual_edge_index, real_edge_attrs):
        # Preprocess features (batch=1)
        x, edge_emb = self.preprocessor(node_feat, real_edge_attrs)
        
        # Virtual encoding

        for encoder in self.v_encoders:
            x = encoder(x, virtual_edge_index) 
        # Real encoding
        for encoder in self.r_encoders:
            x = encoder(x, real_edge_index, edge_emb)
        
        
        # Edge prediction
        src, dst = real_edge_index
        h_src = x.squeeze(0)[src]  # [E, D]
        h_dst = x.squeeze(0)[dst]  # [E, D]
        edge_feat = torch.cat([h_src, h_dst, real_edge_attrs.squeeze(0)], dim=-1)
        alpha = self.predictor(edge_feat).squeeze(-1)  # [1, E]
        return alpha