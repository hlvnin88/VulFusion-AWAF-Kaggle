
import torch
import torch.nn as nn

from transformers import AutoModel
from .awaf import AWAFModule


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

    kwargs = {
        "input_ids": input_ids_g,
        "attention_mask": attention_mask_g
    }

    if position_idx_g is not None:

        kwargs["position_ids"] = position_idx_g

    return encoder(**kwargs)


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

        self.code_encoder = AutoModel.from_pretrained(
            codebert_name
        )

        self.graph_encoder = AutoModel.from_pretrained(
            graphcodebert_name
        )

        self.classifier = MLPClassifier(
            in_dim=hidden_dim,
            hidden_dims=tuple(mlp_hidden_dims),
            dropout=dropout,
            num_classes=2
        )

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

        out_c = self.code_encoder(
            input_ids=input_ids_c,
            attention_mask=attention_mask_c
        )

        e_c = self._cls(out_c)

        # Structural representation

        out_g = _encode_graph(
            self.graph_encoder,
            input_ids_g,
            attention_mask_g,
            position_idx_g
        )

        e_g = self._cls(out_g)

        # Fixed average feature fusion

        fused = (e_c + e_g) / 2.0

        # Vulnerability classification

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

        self.code_encoder = AutoModel.from_pretrained(
            codebert_name
        )

        self.graph_encoder = AutoModel.from_pretrained(
            graphcodebert_name
        )

        self.awaf = AWAFModule(
            hidden_dim
        )

        self.classifier = MLPClassifier(
            in_dim=hidden_dim,
            hidden_dims=tuple(mlp_hidden_dims),
            dropout=dropout,
            num_classes=2
        )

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

        out_c = self.code_encoder(
            input_ids=input_ids_c,
            attention_mask=attention_mask_c
        )

        e_c = self._cls(out_c)

        # Structural representation

        out_g = _encode_graph(
            self.graph_encoder,
            input_ids_g,
            attention_mask_g,
            position_idx_g
        )

        e_g = self._cls(out_g)

        # Adaptive attention and weighted feature fusion

        fused, alpha = self.awaf(
            e_c,
            e_g
        )

        # Vulnerability classification

        logits = self.classifier(fused)

        return logits
