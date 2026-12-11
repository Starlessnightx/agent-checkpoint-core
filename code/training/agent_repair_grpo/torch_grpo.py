"""Optional PyTorch GRPO objective; the orchestration core has no torch dependency."""


def clipped_grpo_loss(new_log_probs, old_log_probs, advantages, clip_epsilon=0.2,
                      reference_log_probs=None, kl_beta=0.0, mask=None):
    import torch

    ratio = torch.exp(new_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
    objective = torch.minimum(unclipped, clipped)
    if reference_log_probs is not None and kl_beta:
        log_ratio = reference_log_probs - new_log_probs
        kl = torch.exp(log_ratio) - log_ratio - 1.0
        objective = objective - kl_beta * kl
    loss = -objective
    if mask is None:
        return loss.mean()
    return (loss * mask).sum() / mask.sum().clamp_min(1)

