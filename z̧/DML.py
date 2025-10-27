"""
Deep Mutual Learning (DML) Loss

Reference:
Zhang et al. "Deep Mutual Learning" CVPR 2018
https://github.com/YingZhangDUT/Deep-Mutual-Learning

Deep Mutual Learning is a simple yet effective approach where an ensemble of students
learn collaboratively and teach each other throughout the training process.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DMLLoss(nn.Module):
    """
    Deep Mutual Learning Loss

    The student network mimics the probability distribution of a peer network
    (typically a teacher) using KL divergence.

    Args:
        temperature (float): Temperature parameter for softmax. Higher temperature
                           produces softer probability distributions. Default: 1.0

    Forward Args:
        logits_student: Raw logits from the student network [batch_size, num_classes]
        logits_peer: Raw logits from the peer/teacher network [batch_size, num_classes]

    Returns:
        loss: KL divergence loss between student and peer distributions
    """

    def __init__(self, temperature=1.0):
        super(DMLLoss, self).__init__()
        self.temperature = temperature

    def forward(self, logits_student, logits_peer):
        """
        Compute DML loss between student and peer networks

        The loss measures how well the student's predictions match the peer's predictions.
        """
        T = self.temperature

        # Convert logits to probability distributions with temperature scaling
        # Student: log probabilities (for KL divergence)
        p_student = F.log_softmax(logits_student / T, dim=1)

        # Peer: probabilities (target distribution)
        p_peer = F.softmax(logits_peer / T, dim=1)

        # KL divergence loss
        # Scaled by T^2 to maintain gradient magnitude across different temperatures
        loss = F.kl_div(p_student, p_peer, reduction='batchmean') * (T * T)

        return loss

    def __repr__(self):
        return f'DMLLoss(temperature={self.temperature})'


if __name__ == '__main__':
    # Simple test
    print("Testing DMLLoss...")

    # Create dummy data
    batch_size = 4
    num_classes = 10

    logits_student = torch.randn(batch_size, num_classes)
    logits_teacher = torch.randn(batch_size, num_classes)

    # Test with different temperatures
    for temp in [1.0, 2.0, 4.0]:
        criterion = DMLLoss(temperature=temp)
        loss = criterion(logits_student, logits_teacher)
        print(f"Temperature: {temp:.1f}, Loss: {loss.item():.4f}")

    print("\nDMLLoss test completed successfully!")
