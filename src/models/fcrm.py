
import torch
import torch.nn as nn

from transformers import AutoModel
from .awaf import AWAFModule
from src.progress import stage, component


# ============================================================
# 1. MLP CLASSIFIER
# ============================================================

class MLPClassifier(nn.Module):

    def __init__(
        self,
        in_dim=768,
        hidden_dims=(512, 256),
        dropout=0.2,
        num_classes=2
    ):

        super().__init__()

        layers = []
        current_dim = in_dim

        for hidden_dim in hidden_dims:

            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

            current_dim = hidden_dim

        layers.append(
            nn.Linear(current_dim, num_classes)
        )

        self.net = nn.Sequential(*layers)

    def forward(self, x):

        return self.net(x)


# ============================================================
# 2. GRAPH REPRESENTATION ENCODING
# ============================================================

def _encode_graph(
    encoder,
    input_ids_g,
    attention_mask_g,
    position_idx_g=None
):

    if position_idx_g is None or attention_mask_g.ndim != 3:
        raise ValueError("Graph-guided attention requires positions and a 3D mask")
    embeddings = encoder.get_input_embeddings()(input_ids_g)
    nodes = position_idx_g.eq(0)
    tokens = position_idx_g.ge(2)
    links = nodes.unsqueeze(2) & tokens.unsqueeze(1) & attention_mask_g.bool()
    weights = links.to(embeddings.dtype)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
    averaged = torch.bmm(weights, embeddings)
    embeddings = torch.where(nodes.unsqueeze(-1), averaged, embeddings)
    return encoder(inputs_embeds=embeddings, attention_mask=attention_mask_g,
                   position_ids=position_idx_g)


# ============================================================
# 3. FCRM: FIXED AVERAGE FEATURE FUSION
# ============================================================

class FCRMBase(nn.Module):

    def __init__(
        self,
        codebert_name,
        graphcodebert_name,
        hidden_dim=768,
        dropout=0.2,
        mlp_hidden_dims=(512, 256)
    ):

        super().__init__()

        with stage("Initialize CodeBERT pretrained encoder"):
            self.code_encoder = AutoModel.from_pretrained(codebert_name)

        with stage("Initialize GraphCodeBERT pretrained encoder"):
            self.graph_encoder = AutoModel.from_pretrained(graphcodebert_name, attn_implementation="eager")

        with stage("Initialize MLP classifier"):
            self.classifier = MLPClassifier(in_dim=hidden_dim, hidden_dims=tuple(mlp_hidden_dims), dropout=dropout, num_classes=2)

    @staticmethod
    def _cls(output):

        return output.last_hidden_state[:, 0, :]

    def forward(
        self,
        input_ids_c,
        attention_mask_c,
        input_ids_g,
        attention_mask_g,
        position_idx_g=None
    ):

        # Semantic representation

        with component("CodeBERT semantic forward", input_ids_c):
            out_c = self.code_encoder(input_ids=input_ids_c, attention_mask=attention_mask_c)
            e_c = self._cls(out_c)

        # Structural representation

        with component("GraphCodeBERT graph-guided forward", input_ids_g):
            out_g = _encode_graph(self.graph_encoder, input_ids_g, attention_mask_g, position_idx_g)
            e_g = self._cls(out_g)

        # Fixed average feature fusion

        with component("Fixed average fusion (0.5 / 0.5)", e_c):
            fused = (e_c + e_g) / 2.0

        # Vulnerability classification

        with component("MLP classification", fused):
            logits = self.classifier(fused)

        return logits


# ============================================================
# 4. FCRM-AWAF: ADAPTIVE WEIGHTED-ATTENTION FUSION
# ============================================================

class FCRMAWAF(nn.Module):

    def __init__(
        self,
        codebert_name,
        graphcodebert_name,
        hidden_dim=768,
        dropout=0.2,
        mlp_hidden_dims=(512, 256)
    ):

        super().__init__()

        with stage("Initialize CodeBERT pretrained encoder"):
            self.code_encoder = AutoModel.from_pretrained(codebert_name)

        with stage("Initialize GraphCodeBERT pretrained encoder"):
            self.graph_encoder = AutoModel.from_pretrained(graphcodebert_name, attn_implementation="eager")

        with stage("Initialize adaptive attention: alpha = sigmoid(W[h_c;h_g]+b)"):
            self.awaf = AWAFModule(hidden_dim)

        with stage("Initialize MLP classifier"):
            self.classifier = MLPClassifier(in_dim=hidden_dim, hidden_dims=tuple(mlp_hidden_dims), dropout=dropout, num_classes=2)

    @staticmethod
    def _cls(output):

        return output.last_hidden_state[:, 0, :]

    def forward(
        self,
        input_ids_c,
        attention_mask_c,
        input_ids_g,
        attention_mask_g,
        position_idx_g=None
    ):

        # Semantic representation

        with component("CodeBERT semantic forward", input_ids_c):
            out_c = self.code_encoder(input_ids=input_ids_c, attention_mask=attention_mask_c)
            e_c = self._cls(out_c)

        # Structural representation

        with component("GraphCodeBERT graph-guided forward", input_ids_g):
            out_g = _encode_graph(self.graph_encoder, input_ids_g, attention_mask_g, position_idx_g)
            e_g = self._cls(out_g)

        # Adaptive attention and weighted feature fusion

        fused, alpha = self.awaf(e_c, e_g)

        # Vulnerability classification

        with component("MLP classification", fused):
            logits = self.classifier(fused)

        return logits
