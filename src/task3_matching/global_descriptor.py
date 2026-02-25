"""
GÖREV 3: Global Descriptor - DINOv2/CLIP Tabanlı
TEKNOFEST 2026 - Havacılıkta Yapay Zeka

Amaç: Zero-shot referans nesne eşleme
Zorluklar:
- Termal ↔ RGB dönüşümü
- Farklı açı/irtifa
- Uydu ↔ Yer görüntüsü
- Görüntü işleme dönüşümleri

Strateji: İki aşamalı
1. Global descriptor (kaba aday) - BU DOSYA
2. Local matching (doğrulama) - local_matcher.py
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import cv2
import torch
import torch.nn as nn
from torchvision import transforms


class GlobalDescriptor:
    """
    DINOv2 veya CLIP tabanlı global özellik çıkarıcı
    Modalite değişimine dayanıklı
    """
    
    def __init__(
        self,
        model_name: str = "dinov2",  # "dinov2" veya "clip"
        model_size: str = "small",   # "small", "base", "large"
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Args:
            model_name: Model tipi ("dinov2" önerilir)
            model_size: Model boyutu (small = hızlı)
            device: 'cuda' veya 'cpu'
        """
        self.model_name = model_name
        self.model_size = model_size
        self.device = device
        
        # Model ve transform
        self.model = self._load_model()
        self.transform = self._get_transform()
        
        # Embedding boyutu
        self.embedding_dim = self._get_embedding_dim()
        
        print(f"✓ Global Descriptor yüklendi: {model_name} ({model_size})")
        print(f"  Device: {device}, Embedding dim: {self.embedding_dim}")
    
    def _load_model(self):
        """Model yükle"""
        if self.model_name == "dinov2":
            return self._load_dinov2()
        elif self.model_name == "clip":
            return self._load_clip()
        else:
            raise ValueError(f"Desteklenmeyen model: {self.model_name}")
    
    def _load_dinov2(self):
        """DINOv2 model yükle"""
        try:
            # Model boyutuna göre seç
            model_map = {
                "small": "dinov2_vits14",
                "base": "dinov2_vitb14",
                "large": "dinov2_vitl14"
            }
            
            model_variant = model_map.get(self.model_size, "dinov2_vits14")
            
            # torch.hub üzerinden yükle
            model = torch.hub.load('facebookresearch/dinov2', model_variant)
            model.eval()
            model.to(self.device)
            
            return model
            
        except Exception as e:
            print(f"⚠️ DINOv2 yüklenemedi: {e}")
            print("   Fallback: Basit CNN descriptor")
            return self._create_simple_cnn_descriptor()
    
    def _load_clip(self):
        """CLIP model yükle"""
        try:
            import clip
            
            # Model boyutuna göre seç
            model_map = {
                "small": "ViT-B/32",
                "base": "ViT-B/16",
                "large": "ViT-L/14"
            }
            
            model_variant = model_map.get(self.model_size, "ViT-B/32")
            model, _ = clip.load(model_variant, device=self.device)
            model.eval()
            
            return model
            
        except ImportError:
            print("⚠️ CLIP kütüphanesi yüklü değil.")
            print("   Yüklemek için: pip install git+https://github.com/openai/CLIP.git")
            return self._create_simple_cnn_descriptor()
    
    def _create_simple_cnn_descriptor(self):
        """Fallback: Basit CNN descriptor"""
        class SimpleCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 64, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(128, 256, 3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1))
                )
                
            def forward(self, x):
                x = self.features(x)
                return x.view(x.size(0), -1)
        
        model = SimpleCNN()
        model.eval()
        model.to(self.device)
        return model
    
    def _get_transform(self):
        """Görüntü dönüşümleri"""
        if self.model_name == "dinov2":
            # DINOv2 standart dönüşüm
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            # Genel dönüşüm
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
    
    def _get_embedding_dim(self) -> int:
        """Embedding boyutunu al"""
        # Test input
        test_input = torch.randn(1, 3, 224, 224).to(self.device)
        
        with torch.no_grad():
            if self.model_name == "clip":
                output = self.model.encode_image(test_input)
            else:
                output = self.model(test_input)
        
        return output.shape[-1]
    
    @torch.no_grad()
    def extract_embedding(
        self,
        image: np.ndarray
    ) -> np.ndarray:
        """
        Görüntüden global embedding çıkar
        
        Args:
            image: RGB görüntü (H, W, 3)
            
        Returns:
            np.ndarray: Embedding vektörü (D,)
        """
        # Ön işleme
        if len(image.shape) == 2:  # Gri seviye
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Transform
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Forward pass
        if self.model_name == "clip":
            embedding = self.model.encode_image(input_tensor)
        else:
            embedding = self.model(input_tensor)
        
        # Normalize (cosine similarity için)
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=-1)
        
        return embedding.cpu().numpy().flatten()
    
    def extract_batch_embeddings(
        self,
        images: List[np.ndarray],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Toplu görüntülerden embedding çıkar
        
        Args:
            images: RGB görüntü listesi
            batch_size: Batch boyutu
            
        Returns:
            np.ndarray: Embedding matrisi (N, D)
        """
        embeddings = []
        
        # Batch'ler halinde işle
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            # Transform batch
            batch_tensors = []
            for img in batch:
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                batch_tensors.append(self.transform(img))
            
            batch_tensor = torch.stack(batch_tensors).to(self.device)
            
            # Forward pass
            with torch.no_grad():
                if self.model_name == "clip":
                    batch_embeddings = self.model.encode_image(batch_tensor)
                else:
                    batch_embeddings = self.model(batch_tensor)
                
                # Normalize
                batch_embeddings = torch.nn.functional.normalize(
                    batch_embeddings, p=2, dim=-1
                )
                
                embeddings.append(batch_embeddings.cpu().numpy())
        
        return np.vstack(embeddings)
    
    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        İki embedding arası cosine similarity
        
        Args:
            embedding1, embedding2: Embedding vektörleri
            
        Returns:
            float: Similarity skoru [0, 1]
        """
        # Cosine similarity
        similarity = np.dot(embedding1, embedding2)
        return float(similarity)
    
    def find_top_k_matches(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Query için en iyi K adayı bul
        
        Args:
            query_embedding: Query embedding (D,)
            candidate_embeddings: Aday embeddings (N, D)
            k: Top-K sayısı
            
        Returns:
            List[Tuple[int, float]]: (index, similarity) çiftleri
        """
        # Batch cosine similarity
        similarities = np.dot(candidate_embeddings, query_embedding)
        
        # Top-K
        top_k_indices = np.argsort(similarities)[::-1][:k]
        top_k_scores = similarities[top_k_indices]
        
        return list(zip(top_k_indices.tolist(), top_k_scores.tolist()))


# Kullanım örneği
if __name__ == "__main__":
    # Descriptor oluştur
    descriptor = GlobalDescriptor(
        model_name="dinov2",
        model_size="small",
        device="cpu"  # Demo için CPU
    )
    
    # Test görüntüleri
    print("\n=== Embedding Çıkarma Testi ===")
    
    # Referans görüntü
    ref_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    ref_embedding = descriptor.extract_embedding(ref_image)
    print(f"Referans embedding: {ref_embedding.shape}")
    
    # Aday görüntüler
    candidates = [
        np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        for _ in range(10)
    ]
    
    candidate_embeddings = descriptor.extract_batch_embeddings(candidates)
    print(f"Aday embeddings: {candidate_embeddings.shape}")
    
    # Top-3 eşleşme
    matches = descriptor.find_top_k_matches(ref_embedding, candidate_embeddings, k=3)
    print(f"\nTop-3 Eşleşme:")
    for idx, score in matches:
        print(f"  Aday {idx}: similarity = {score:.4f}")
