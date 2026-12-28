from __future__ import annotations
import numpy as np


class FaceEmbedder:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self._mtcnn = None
        self._resnet = None

    def _load(self):
        if hasattr(self, "_has_ml"):
            return

        # No fallback: without FaceNet there is no face recognition, so fail.
        import torch
        from facenet_pytorch import MTCNN, InceptionResnetV1
        self._mtcnn = MTCNN(image_size=160, margin=0, device=self.device)
        self._resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        self._torch = torch
        self._has_ml = True

    def embed(self, pil_image) -> np.ndarray:
        self._load()
        face_tensor = self._mtcnn(pil_image)
        if face_tensor is None:
            raise ValueError("No face detected in image")

        with self._torch.no_grad():
            emb = self._resnet(face_tensor.unsqueeze(0).to(self.device))
        emb = emb.squeeze(0).cpu().numpy()
        return emb / np.linalg.norm(emb)

    def embed_array(self, np_image_uint8: np.ndarray) -> np.ndarray:
        from PIL import Image
        pil_image = Image.fromarray(np_image_uint8)
        return self.embed(pil_image)

    def embed_cropped_array(self, cropped_np_uint8: np.ndarray) -> np.ndarray:
        self._load()
        face_tensor = self._torch.tensor(cropped_np_uint8, dtype=self._torch.float32).permute(2, 0, 1)
        face_tensor = (face_tensor - 127.5) / 128.0

        with self._torch.no_grad():
            emb = self._resnet(face_tensor.unsqueeze(0).to(self.device))
        emb = emb.squeeze(0).cpu().numpy()
        return emb / np.linalg.norm(emb)
