import torch
from torch import nn, Tensor
import torch.nn.functional as F


class StyleEmbeddingDiscriminator(nn.Module):
    """Self-supervised patch encoder used as a frozen perceptual style judge."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_layers: int = 3,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        layers: list[nn.Module] = []
        channels = in_channels
        output_channels = base_channels
        for _ in range(num_layers):
            layers.extend(
                [
                    nn.Conv2d(channels, output_channels, kernel_size=4, stride=2, padding=1),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            channels = output_channels
            output_channels = min(output_channels * 2, 512)
        self.features = nn.Sequential(*layers)
        self.projection = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, embedding_dim),
        )

    def forward(self, images: Tensor) -> Tensor:
        features = self.features(images)
        pooled = torch.nn.functional.adaptive_avg_pool2d(features, 1).flatten(1)
        return torch.nn.functional.normalize(self.projection(pooled), dim=1)


@torch.no_grad()
def spherical_kmeans(
    embeddings: Tensor,
    num_clusters: int,
    iterations: int = 5,
) -> tuple[Tensor, Tensor]:
    """Create detached minibatch pseudo-labels with cosine-distance k-means."""
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError("Clustering requires an N x D tensor with at least two samples")
    if num_clusters < 2 or iterations < 1:
        raise ValueError("num_clusters must be at least two and iterations must be positive")
    normalized = F.normalize(embeddings.detach(), dim=1)
    cluster_count = min(num_clusters, normalized.shape[0])
    initial_indices = torch.randperm(normalized.shape[0], device=normalized.device)[:cluster_count]
    centroids = normalized.index_select(0, initial_indices)
    labels = torch.zeros(normalized.shape[0], dtype=torch.long, device=normalized.device)
    for _ in range(iterations):
        labels = (normalized @ centroids.transpose(0, 1)).argmax(dim=1)
        updated: list[Tensor] = []
        for cluster_index in range(cluster_count):
            members = normalized[labels == cluster_index]
            updated.append(members.mean(dim=0) if members.shape[0] else centroids[cluster_index])
        centroids = F.normalize(torch.stack(updated), dim=1)
    labels = (normalized @ centroids.transpose(0, 1)).argmax(dim=1)
    return labels, centroids


def pseudo_label_style_loss(
    first: Tensor,
    second: Tensor,
    labels: Tensor,
    centroids: Tensor,
    temperature: float = 0.1,
) -> Tensor:
    """Pull two patches from each image toward its detached style pseudo-class."""
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("Style embeddings must be equally shaped N x D tensors")
    if labels.shape != (first.shape[0],) or centroids.ndim != 2 or centroids.shape[1] != first.shape[1]:
        raise ValueError("Pseudo-label or centroid shape does not match embeddings")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    detached_centroids = F.normalize(centroids.detach(), dim=1)
    first_logits = F.normalize(first, dim=1) @ detached_centroids.transpose(0, 1) / temperature
    second_logits = F.normalize(second, dim=1) @ detached_centroids.transpose(0, 1) / temperature
    return 0.5 * (F.cross_entropy(first_logits, labels) + F.cross_entropy(second_logits, labels))


def symmetric_patch_style_loss(generated: Tensor, reference: Tensor) -> Tensor:
    """Match unordered per-image patch embeddings in both directions.

    Inputs are shaped ``N x P x D``. Nearest-neighbor matching avoids assuming
    that a patch from a reference identity is spatially aligned with the
    generated identity, while the symmetric term discourages mode collapse to
    only one reference patch.
    """
    if generated.shape != reference.shape or generated.ndim != 3:
        raise ValueError("Patch style embeddings must be equally shaped N x P x D tensors")
    if generated.shape[1] < 2:
        raise ValueError("Patch style matching requires at least two patches per image")
    generated = F.normalize(generated, dim=2)
    reference = F.normalize(reference.detach(), dim=2)
    similarities = generated @ reference.transpose(1, 2)
    generated_to_reference = similarities.max(dim=2).values.mean()
    reference_to_generated = similarities.max(dim=1).values.mean()
    return 1.0 - 0.5 * (generated_to_reference + reference_to_generated)



def symmetric_contrastive_loss(first: Tensor, second: Tensor, temperature: float = 0.1) -> Tensor:
    """InfoNCE for two views, using every other image in the batch as a negative."""
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("Contrastive embeddings must be equally shaped N x D tensors")
    if first.shape[0] < 2:
        raise ValueError("Contrastive learning requires at least two image pairs")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    first = F.normalize(first, dim=1)
    second = F.normalize(second, dim=1)
    logits = first @ second.transpose(0, 1) / temperature
    labels = torch.arange(first.shape[0], device=first.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels))



def _non_overlapping_patches(images: Tensor, patch_size: int) -> tuple[Tensor, Tensor]:
    """Sample two distinct cells from a non-overlapping patch grid per image."""
    if images.ndim != 4:
        raise ValueError("Images must be an N x C x H x W tensor")
    if patch_size < 1 or patch_size > min(images.shape[2:]):
        raise ValueError("style_patch_size must fit inside the training images")
    rows, columns = images.shape[2] // patch_size, images.shape[3] // patch_size
    cell_count = rows * columns
    if cell_count < 2:
        raise ValueError("style_patch_size must leave at least two non-overlapping image patches")
    tiles = images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(
        images.shape[0], cell_count, images.shape[1], patch_size, patch_size
    )
    first_indices = torch.randint(cell_count, (images.shape[0],), device=images.device)
    second_indices = torch.randint(cell_count - 1, (images.shape[0],), device=images.device)
    second_indices += (second_indices >= first_indices).to(second_indices.dtype)
    batch_indices = torch.arange(images.shape[0], device=images.device)
    return tiles[batch_indices, first_indices], tiles[batch_indices, second_indices]
