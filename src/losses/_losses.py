import math

import torch


class JSD_Loss(torch.nn.Module):
    """Jensen-Shannon Divergence Loss for Hierarchical Learning"""

    def __init__(self):
        super(JSD_Loss, self).__init__()

    def forward(
        self,
        target_dist: torch.Tensor,  # target distribution
        source_dist_1: torch.Tensor,  # src_1 to project
        source_dist_2: torch.Tensor,  # src_2 to project
        t_source1_tar,  # transition matrix from src_1 to target
        t_source2_tar,  # transition matrix from src_2 to target
    ):

        # Softmax the target distribution
        target_dist = target_dist.log_softmax(dim=1)

        # Adapt transition matrix to the dimension ex. [M, i] -> [M, i, 1, 1]
        if source_dist_2.dim() == 4:
            t_src2_tar_broad = t_source2_tar[..., None, None]
            t_src1_tar_broad = t_source1_tar[..., None, None]
        else:
            t_src2_tar_broad = t_source2_tar
            t_src1_tar_broad = t_source1_tar

        # Repeat over batch dimension [M, i, 1, 1] -> [B, M, i, 1, 1]
        tupd_src1_tar = t_src1_tar_broad.unsqueeze(0).repeat(
            source_dist_1.shape[0], *([1] * (source_dist_1.dim()))
        )
        tupd_src2_tar = t_src2_tar_broad.unsqueeze(0).repeat(
            source_dist_2.shape[0], *([1] * (source_dist_2.dim()))
        )

        # Compute the projected distribution from src_1, src_2
        lse2_src1 = torch.logsumexp(source_dist_1, dim=1, keepdim=True)
        temp = source_dist_1.unsqueeze(1)
        lse2_proj1_src1 = torch.logsumexp(temp + tupd_src1_tar.log_softmax(1), dim=2)
        pseudo_loss_src1 = lse2_proj1_src1 - lse2_src1

        lse2_src2 = torch.logsumexp(source_dist_2, dim=1, keepdim=True)
        temp = source_dist_2.unsqueeze(1)
        lse2_proj1_src2 = torch.logsumexp(temp + tupd_src2_tar.log_softmax(1), dim=2)
        pseudo_loss_src2 = lse2_proj1_src2 - lse2_src2

        # Compute consensus as geometric mean of target and projected distributions
        p_consensus = (
            (pseudo_loss_src1 + pseudo_loss_src2 + target_dist) / 3
        ).log_softmax(dim=1)

        # Compute JSD distance between consensus and target/projected distribution
        KLD_loss = torch.nn.KLDivLoss(reduction="sum", log_target=True)

        eps = 1e-6
        m1 = torch.clamp(0.5 * (target_dist.exp() + p_consensus.exp()), eps, 1).log()
        m2 = torch.clamp(
            0.5 * (pseudo_loss_src1.exp() + p_consensus.exp()), eps, 1
        ).log()
        m3 = torch.clamp(
            0.5 * (pseudo_loss_src2.exp() + p_consensus.exp()), eps, 1
        ).log()

        p1 = KLD_loss(target_dist, m1)
        p2 = KLD_loss(pseudo_loss_src1, m2)
        p3 = KLD_loss(pseudo_loss_src2, m3)
        p_1 = KLD_loss(p_consensus, m1)
        p_2 = KLD_loss(p_consensus, m2)
        p_3 = KLD_loss(p_consensus, m3)

        p1 = 0.5 * (p_1 + p1)
        p2 = 0.5 * (p_2 + p2)
        p3 = 0.5 * (p_3 + p3)

        p1_norm = p_consensus.size(0) * math.log(p_consensus.size(1))
        p2_norm = p_consensus.size(0) * math.log(p_consensus.size(1))
        p3_norm = p_consensus.size(0) * math.log(p_consensus.size(1))

        if source_dist_2.dim() == 4:  # Adjust normalization considering H, W dimensions
            p1_norm *= p_consensus.size(2) * p_consensus.size(3)
            p2_norm *= p_consensus.size(2) * p_consensus.size(3)
            p3_norm *= p_consensus.size(2) * p_consensus.size(3)

        p1 /= p1_norm
        p2 /= p2_norm
        p3 /= p3_norm

        # Return average penalty
        return (p1 + p2 + p3) / 3, p_consensus


class JSD_loss_test_1(torch.nn.Module):
    """Jensen-Shannon Divergence Loss for Hierarchical Learning"""

    def __init__(self):
        super(JSD_loss_test_1, self).__init__()

    def forward(
        self,
        target_dist: torch.Tensor,  # target distribution
        source_dist: torch.Tensor,  # src_1 to project
        t_source_tar,  # transition matrix from src to target
    ):
        # Softmax the target distribution
        target_dist = target_dist.log_softmax(dim=1)

        # Adapt transition matrix to the dimension ex. [M, i] -> [M, i, 1, 1]
        if source_dist.dim() == 4:
            t_src_tar_broad = t_source_tar[..., None, None]
        else:
            t_src_tar_broad = t_source_tar

        # Repeat over batch dimension [M, i, 1, 1] -> [B, M, i, 1, 1]
        tupd_src_tar = t_src_tar_broad.unsqueeze(0).repeat(
            source_dist.shape[0], *([1] * (source_dist.dim()))
        )

        # Compute the projected distribution from src_1, src_2
        lse_src = torch.logsumexp(source_dist, dim=1, keepdim=True)
        temp = source_dist.unsqueeze(1)
        lse_proj_src = torch.logsumexp(temp + tupd_src_tar.log_softmax(1), dim=2)
        pseudo_loss_src = lse_proj_src - lse_src

        # Compute consensus as geometric mean of target and projected distributions
        p_consensus = (
            (pseudo_loss_src + target_dist) / 2
        ).log_softmax(dim=1)

        # Compute JSD distance between consensus and target/projected distribution
        KLD_loss = torch.nn.KLDivLoss(reduction="sum", log_target=True)

        eps = 1e-6
        m1 = torch.clamp(0.5 * (target_dist.exp() + p_consensus.exp()), eps, 1).log()
        m2 = torch.clamp(
            0.5 * (pseudo_loss_src.exp() + p_consensus.exp()), eps, 1
        ).log()

        p1 = KLD_loss(target_dist, m1)
        p2 = KLD_loss(pseudo_loss_src, m2)
        p_1 = KLD_loss(p_consensus, m1)
        p_2 = KLD_loss(p_consensus, m2)

        p1 = 0.5 * (p_1 + p1)
        p2 = 0.5 * (p_2 + p2)

        p1_norm = p_consensus.size(0) * math.log(p_consensus.size(1))
        p2_norm = p_consensus.size(0) * math.log(p_consensus.size(1))

        if source_dist.dim() == 4:  # Adjust normalization considering H, W dimensions
            p1_norm *= p_consensus.size(2) * p_consensus.size(3)
            p2_norm *= p_consensus.size(2) * p_consensus.size(3)

        p1 /= p1_norm
        p2 /= p2_norm

        # Return average penalty
        return (p1 + p2) / 2, p_consensus


class JSD_loss_test_2(torch.nn.Module):
    """Jensen-Shannon Divergence Loss for Hierarchical Learning"""

    def __init__(self):
        super(JSD_loss_test_2, self).__init__()

    def forward(
        self,
        target_dist: torch.Tensor,  # target distribution
        source_dist: torch.Tensor,  # src_1 to project
        t_source_tar,  # transition matrix from src to target
    ):
        # Softmax the target distribution
        target_dist = target_dist.log_softmax(dim=1)

        # Adapt transition matrix to the dimension ex. [M, i] -> [M, i, 1, 1]
        if source_dist.dim() == 4:
            t_src_tar_broad = t_source_tar[..., None, None]
        else:
            t_src_tar_broad = t_source_tar

        # Repeat over batch dimension [M, i, 1, 1] -> [B, M, i, 1, 1]
        tupd_src_tar = t_src_tar_broad.unsqueeze(0).repeat(
            source_dist.shape[0], *([1] * (source_dist.dim()))
        )

        # Compute the projected distribution from src_1, src_2
        lse_src = torch.logsumexp(source_dist, dim=1, keepdim=True)
        temp = source_dist.unsqueeze(1)
        lse_proj_src = torch.logsumexp(temp + tupd_src_tar.log_softmax(1), dim=2)
        pseudo_loss_src = lse_proj_src - lse_src

        # Compute JSD distance between consensus and target/projected distribution
        KLD_loss = torch.nn.KLDivLoss(reduction="sum", log_target=True)

        eps = 1e-6
        m = torch.clamp(0.5 * (target_dist.exp() + pseudo_loss_src.exp()), eps, 1).log()
        p1 = KLD_loss(target_dist, m)
        p_1 = KLD_loss(pseudo_loss_src, m)
        p = 0.5 * (p_1 + p1)


        p_norm = target_dist.size(0) * math.log(target_dist.size(1))

        if source_dist.dim() == 4:  # Adjust normalization considering H, W dimensions
            p_norm *= target_dist.size(2) * target_dist.size(3)

        p /= p_norm

        return p