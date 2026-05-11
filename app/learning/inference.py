from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.models.mobilenet import mobilenet_v2


class MobileNetV2FeatureExtractor(nn.Module):
    def __init__(self, out_features=512, pretrained=True):
        super().__init__()
        if pretrained:
            backbone = mobilenet_v2(weights="IMAGENET1K_V1")
            # Remove the final classifier layer
            self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        else:
            backbone = mobilenet_v2(weights=None)  # No pretrained weights
            self.backbone = nn.Sequential(*list(backbone.children())[:-1])

        self.proj = nn.Conv1d(1280, out_features, kernel_size=1)
        self.out_features = out_features

    def forward(self, x):
        feats = self.backbone(x)
        feats = feats.mean(dim=[-2, -1])

        feats = feats.unsqueeze(-1)
        feats = self.proj(feats)
        feats = feats.squeeze(-1)

        return feats


class CnnGru(nn.Module):
    def __init__(
        self,
        num_classes,
        cnn_out_features=512,
        rnn_hidden_size=256,
        rnn_num_layers=2,
        rnn_dropout=0.2,
        bidirectional=True,
        cnn_pretrained=True,
    ):
        super().__init__()

        self.cnn_feature_extractor = MobileNetV2FeatureExtractor(
            out_features=cnn_out_features, pretrained=cnn_pretrained
        )

        self.rnn = nn.GRU(
            input_size=cnn_out_features,
            hidden_size=rnn_hidden_size,
            num_layers=rnn_num_layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=bidirectional,
        )

        fc_input_features = rnn_hidden_size * 2 if bidirectional else rnn_hidden_size
        self.fc = nn.Linear(fc_input_features, num_classes)

    def forward(self, batched_sequences):
        batch_size, seq_len, C, H, W = batched_sequences.shape

        frames_flat = batched_sequences.view(
            batch_size * seq_len, C, H, W
        )  # (B*T, C, H, W)

        cnn_feats_flat = self.cnn_feature_extractor(frames_flat)

        cnn_feats_reshaped_for_rnn = cnn_feats_flat.view(batch_size, seq_len, -1)

        rnn_out, _ = self.rnn(cnn_feats_reshaped_for_rnn)

        pooled_features = rnn_out.mean(dim=1)

        logits = self.fc(pooled_features)

        return logits


class WlaslSignPredictor:
    def __init__(self, labels, model_path, window_size=16, device="cpu"):
        self.labels = labels
        self.model_labels = []
        self.window_size = window_size
        self.device = torch.device(device)
        self.model_path = Path(model_path)
        self.model = self._load_model()

    def _infer_num_classes(self, state_dict):
        fc_weight = state_dict.get("fc.weight")
        if fc_weight is None:
            raise ValueError("Checkpoint state_dict is missing `fc.weight`.")
        return int(fc_weight.shape[0])

    def _resolve_model_labels(self, checkpoint, num_classes):
        if isinstance(checkpoint, dict):
            id_gloss_map = checkpoint.get("id_gloss_map")
            if isinstance(id_gloss_map, dict):
                try:
                    labels = [id_gloss_map[idx] for idx in range(num_classes)]
                    if len(labels) == num_classes:
                        return labels
                except KeyError:
                    pass

            for key in ("labels", "classes", "class_names"):
                candidate = checkpoint.get(key)
                if isinstance(candidate, list) and len(candidate) == num_classes:
                    return candidate

        return [f"CLASS_{idx}" for idx in range(num_classes)]

    def _load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        checkpoint = torch.load(self.model_path, map_location=self.device)
        state_dict = (
            checkpoint["state_dict"]
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint
            else checkpoint
        )
        num_classes = self._infer_num_classes(state_dict)
        model = CnnGru(num_classes=num_classes, cnn_pretrained=False)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        self.model_labels = self._resolve_model_labels(checkpoint, num_classes)
        return model

    def _decode_frame(self, frame_bytes):
        encoded = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Failed to decode incoming frame bytes.")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame / 255.0
        tensor = torch.tensor(frame, dtype=torch.float32, device=self.device)
        return tensor.permute(2, 0, 1)

    def _prepare_window(self, frame_window):
        if not frame_window:
            raise ValueError("No frames were provided for inference.")

        frames = [self._decode_frame(frame_bytes) for frame_bytes in frame_window]
        sequence = torch.stack(frames)

        seq_len = sequence.shape[0]
        if seq_len > self.window_size:
            sequence = sequence[: self.window_size]
        elif seq_len < self.window_size:
            pad_shape = (
                self.window_size - seq_len,
                sequence.shape[1],
                sequence.shape[2],
                sequence.shape[3],
            )
            pad = torch.zeros(pad_shape, dtype=sequence.dtype, device=self.device)
            sequence = torch.cat([sequence, pad], dim=0)

        return sequence.unsqueeze(0)

    def predict(self, _target_label, frame_window):
        if not self.model_labels:
            return {
                "labels": [],
                "probabilities": [],
                "top_label": "",
                "top_confidence": 0.0,
                "window_size": self.window_size,
            }

        model_input = self._prepare_window(frame_window)
        with torch.no_grad():
            logits = self.model(model_input)
            probabilities = F.softmax(logits, dim=1).squeeze(0).tolist()

        top_index = max(range(len(probabilities)), key=probabilities.__getitem__)
        top_label = self.model_labels[top_index]
        top_confidence = probabilities[top_index]

        return {
            "labels": self.model_labels,
            "probabilities": probabilities,
            "top_label": top_label,
            "top_confidence": top_confidence,
            "window_size": self.window_size,
        }
