import torch
import torch.nn as nn
import torch.nn.functional as F
from layer import lncRNA_encoder, disease_encoder, decoder2


class LCAFusion(nn.Module):

    def __init__(self, feature_dim, dropout=0.2):
        super(LCAFusion, self).__init__()
        self.feature_dim = feature_dim

        self.channel_attention = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim * 2),
        )

        self.spatial_attention = nn.Sequential(
            nn.Linear(2, 1),
            nn.ReLU(),
            nn.Linear(1, 2),
        )

        self.sigmoid = nn.Sigmoid()

        self.layer_norm = nn.LayerNorm(feature_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, views):
        view1, view2 = views
        N, feat_dim = view1.shape

        # Preserve the view axis for joint channel and view attention.
        stacked_features = torch.stack([view1, view2], dim=2)
        stacked_flat = stacked_features.view(N, feat_dim * 2)

        channel_att = self.channel_attention(stacked_flat)
        channel_att = self.sigmoid(channel_att.view(N, feat_dim, 2))

        view_means = torch.stack([view1.mean(dim=1), view2.mean(dim=1)], dim=1)
        spatial_att = self.spatial_attention(view_means)
        spatial_att = self.sigmoid(spatial_att).unsqueeze(1)

        combined_att = channel_att * spatial_att

        attended_view1 = view1 * combined_att[:, :, 0]
        attended_view2 = view2 * combined_att[:, :, 1]

        # Add an unweighted residual to stabilize multi-view fusion.
        weighted_fusion = (attended_view1 + attended_view2) / 2

        base_features = (view1 + view2) / 2
        fused_feature = weighted_fusion + base_features

        fused_feature = self.layer_norm(fused_feature)
        fused_feature = self.dropout(fused_feature)

        return fused_feature, combined_att


class HGCMLDA(nn.Module):

    def __init__(self, lnc_num, dis_num, hidden_list, num_proj_hidden, args):
        super(HGCMLDA, self).__init__()

        self.lnc_num = lnc_num
        self.dis_num = dis_num
        self.hidden_list = hidden_list
        self.num_proj_hidden = num_proj_hidden
        self.args = args
        self.tau = 0.8

        feature_dim = hidden_list[-1]

        self.lnc_hgcn_theta = nn.Linear(feature_dim, feature_dim, bias=False)
        self.dis_hgcn_theta = nn.Linear(feature_dim, feature_dim, bias=False)
        self.activation_func = nn.LeakyReLU(0.2)

        self.ln_hgcn_lnc = nn.LayerNorm(feature_dim)
        self.ln_hgcn_dis = nn.LayerNorm(feature_dim)

        self.lnc_encoder = nn.Sequential(
            nn.Linear(lnc_num, hidden_list[0]),
            nn.Tanh(),
            nn.Linear(hidden_list[0], hidden_list[1]),
            nn.Tanh()
        )

        self.dis_encoder = nn.Sequential(
            nn.Linear(dis_num, hidden_list[0]),
            nn.Tanh(),
            nn.Linear(hidden_list[0], hidden_list[1]),
            nn.Tanh()
        )

        self.lnc_attention = LCAFusion(feature_dim, dropout=0.2)
        self.dis_attention = LCAFusion(feature_dim, dropout=0.2)

        self.lnc_proj_head = nn.Sequential(
            nn.Linear(feature_dim, num_proj_hidden),
            nn.ReLU(),
            nn.Linear(num_proj_hidden, num_proj_hidden)
        )

        self.dis_proj_head = nn.Sequential(
            nn.Linear(feature_dim, num_proj_hidden),
            nn.ReLU(),
            nn.Linear(num_proj_hidden, num_proj_hidden)
        )

        self.lnc_vae_encoder = lncRNA_encoder(num_in_lncRNA=dis_num, num_hidden=64, dropout=0.5, act=torch.tanh)
        self.dis_vae_encoder = disease_encoder(num_in_disease=lnc_num, num_hidden=64, dropout=0.5, act=torch.tanh)
        self.vae_decoder = decoder2(dropout=0.0, act=torch.relu)

        self.lnc_mean = nn.Linear(64, 32)
        self.lnc_log_std = nn.Linear(64, 32)
        self.dis_mean = nn.Linear(64, 32)
        self.dis_log_std = nn.Linear(64, 32)

        self.lnc_mlp = nn.Sequential(
            nn.Linear(feature_dim + 32, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.Tanh()
        )

        self.dis_mlp = nn.Sequential(
            nn.Linear(feature_dim + 32, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.Tanh()
        )

    def hypergraph_convolution(self, features, hypergraph, theta_layer, layer_norm=None):
        features_transformed = theta_layer(features)

        try:
            if features.shape[0] == hypergraph.shape[0]:
                out = torch.mm(hypergraph, features_transformed)
                if out.shape == features.shape:
                    out = out + features

                if layer_norm is not None:
                    out = layer_norm(out)

                return self.activation_func(out)
            else:
                return features_transformed
        except:
            return features_transformed

    def contrastive_loss(self, view1, view2):
        # Align paired views while treating within-view samples as negatives.
        view1 = F.normalize(view1, dim=1)
        view2 = F.normalize(view2, dim=1)
        N = view1.shape[0]

        S_12 = torch.mm(view1, view2.T) / self.tau
        S_11 = torch.mm(view1, view1.T) / self.tau

        mask = torch.ones(N, N, dtype=torch.bool, device=view1.device).fill_diagonal_(0)
        S_11_neg = S_11[mask].view(N, -1)
        S_all = torch.cat([S_12, S_11_neg], dim=1)
        S_pos = S_12.diag()

        Denominator = torch.logsumexp(S_all, dim=1)
        Numerator = S_pos
        loss_1_to_2 = -(Numerator - Denominator).mean()

        S_21 = S_12.T
        S_22 = torch.mm(view2, view2.T) / self.tau
        mask_2 = torch.ones(N, N, dtype=torch.bool, device=view1.device).fill_diagonal_(0)
        S_22_neg = S_22[mask_2].view(N, -1)
        S_all_2 = torch.cat([S_21, S_22_neg], dim=1)
        S_pos_2 = S_21.diag()
        Denominator_2 = torch.logsumexp(S_all_2, dim=1)
        Numerator_2 = S_pos_2
        loss_2_to_1 = -(Numerator_2 - Denominator_2).mean()

        return 0.5 * loss_1_to_2 + 0.5 * loss_2_to_1

    def reparameterize(self, mean, log_std):
        std = torch.exp(0.5 * log_std)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, lnc_sim, dis_sim, G_lnc_Kn, G_lnc_Gm, G_dis_Kn, G_dis_Gm, train_adj, train_adj_T):

        lnc_vae_feat = self.lnc_vae_encoder(train_adj)
        self.z_lncRNA_mean = self.lnc_mean(lnc_vae_feat)
        self.z_lncRNA_log_std = self.lnc_log_std(lnc_vae_feat)
        z_lncRNA = self.reparameterize(self.z_lncRNA_mean, self.z_lncRNA_log_std)

        dis_vae_feat = self.dis_vae_encoder(train_adj_T)
        self.z_disease_mean = self.dis_mean(dis_vae_feat)
        self.z_disease_log_std = self.dis_log_std(dis_vae_feat)
        z_disease = self.reparameterize(self.z_disease_mean, self.z_disease_log_std)

        # Reconstruct associations from variational latent representations.
        reconstruction_VAE = self.vae_decoder(z_lncRNA, z_disease)
        reconstruction_VAE = torch.clamp(reconstruction_VAE, 0, 100)

        lnc_feat = self.lnc_encoder(lnc_sim)
        dis_feat = self.dis_encoder(dis_sim)

        # Encode KNN and GMM hypergraphs as complementary structural views.
        lnc_feat_kn = self.hypergraph_convolution(lnc_feat, G_lnc_Kn, self.lnc_hgcn_theta, self.ln_hgcn_lnc)
        lnc_feat_gm = self.hypergraph_convolution(lnc_feat, G_lnc_Gm, self.lnc_hgcn_theta, self.ln_hgcn_lnc)
        dis_feat_kn = self.hypergraph_convolution(dis_feat, G_dis_Kn, self.dis_hgcn_theta, self.ln_hgcn_dis)
        dis_feat_gm = self.hypergraph_convolution(dis_feat, G_dis_Gm, self.dis_hgcn_theta, self.ln_hgcn_dis)

        lnc_views = [lnc_feat_kn, lnc_feat_gm]
        lnc_feat_final, _ = self.lnc_attention(lnc_views)

        dis_views = [dis_feat_kn, dis_feat_gm]
        dis_feat_final, _ = self.dis_attention(dis_views)


        lnc_proj_kn = self.lnc_proj_head(lnc_feat_kn)
        lnc_proj_gm = self.lnc_proj_head(lnc_feat_gm)
        lnc_cl_loss = self.contrastive_loss(lnc_proj_kn, lnc_proj_gm)

        dis_proj_kn = self.dis_proj_head(dis_feat_kn)
        dis_proj_gm = self.dis_proj_head(dis_feat_gm)
        dis_cl_loss = self.contrastive_loss(dis_proj_kn, dis_proj_gm)

        lnc_combined = torch.cat([lnc_feat_final, z_lncRNA], dim=1)
        dis_combined = torch.cat([dis_feat_final, z_disease], dim=1)

        ZL = self.lnc_mlp(lnc_combined)
        ZD = self.dis_mlp(dis_combined)

        # Decode association probabilities from the final node embeddings.
        score = torch.sigmoid(torch.mm(ZL, ZD.t()))
        score = torch.clamp(score, 1e-6, 1 - 1e-6)

        return score, lnc_cl_loss, dis_cl_loss, reconstruction_VAE
