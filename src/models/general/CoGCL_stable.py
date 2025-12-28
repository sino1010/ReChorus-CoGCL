import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel


class CoGCLStable(GeneralModel):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = [
        'emb_size',
        'n_layers',
        'cl_weight',
        'vq_loss_weight',
        'drop_p',
    ]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64, help='Embedding dimension.')
        parser.add_argument('--n_layers', type=int, default=3, help='Number of LightGCN layers.')
        parser.add_argument('--reg_weight', type=float, default=1e-4, help='L2 regularization weight.')
        parser.add_argument('--require_pow', type=int, default=1, help='Use squared norm in reg loss.')

        parser.add_argument('--user_code_num', type=int, default=4, help='Number of user codebooks.')
        parser.add_argument('--item_code_num', type=int, default=4, help='Number of item codebooks.')
        parser.add_argument('--user_code_size', type=int, default=256, help='Entries per user codebook.')
        parser.add_argument('--item_code_size', type=int, default=256, help='Entries per item codebook.')
        parser.add_argument('--code_batch_size', type=int, default=10240, help='Batch size when extracting codes.')
        parser.add_argument('--code_dist', type=str, default='cos', help='Distance metric for VQ: cos or l2.')
        parser.add_argument('--code_dist_tau', type=float, default=0.2, help='Temperature for cosine distance.')
        parser.add_argument('--vq_type', type=str, default='rq', help='Quantizer type: rq or pq.')
        parser.add_argument('--vq_ema', type=int, default=0, help='Use EMA updates in quantizer.')
        parser.add_argument('--vq_loss_weight', type=float, default=1.0, help='Weight for VQ loss.')

        parser.add_argument('--cl_weight', type=float, default=0.1, help='Weight for augmentation contrastive loss.')
        parser.add_argument('--sim_cl_weight', type=float, default=0.0, help='Weight for code-similarity CL loss.')
        parser.add_argument('--cl_tau', type=float, default=0.2, help='Temperature for contrastive loss.')

        parser.add_argument('--data_aug_delay', type=int, default=0, help='Epoch delay before augmentations start.')
        parser.add_argument('--graph_replace_p', type=float, default=0.2, help='Portion of edges to replace.')
        parser.add_argument('--graph_add_p', type=float, default=0.2, help='Portion of edges to add.')
        parser.add_argument('--drop_p', type=float, default=0.1, help='Dropout ratio during propagation.')
        parser.add_argument('--drop_fwd', type=int, default=1, help='Apply dropout in main forward pass.')

        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)

        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.reg_weight = args.reg_weight
        self.require_pow = bool(args.require_pow)
        self.drop_p = args.drop_p
        self.drop_fwd = bool(args.drop_fwd)

        self.user_code_num = args.user_code_num
        self.item_code_num = args.item_code_num
        self.user_code_size = args.user_code_size
        self.item_code_size = args.item_code_size
        self.code_batch_size = args.code_batch_size
        self.code_dist = args.code_dist
        self.code_dist_tau = args.code_dist_tau
        self.vq_type = args.vq_type
        self.vq_ema = bool(args.vq_ema)
        self.vq_loss_weight = args.vq_loss_weight

        self.cl_weight = args.cl_weight
        self.sim_cl_weight = args.sim_cl_weight
        self.cl_tau = args.cl_tau

        self.data_aug_delay = args.data_aug_delay
        self.graph_replace_p = args.graph_replace_p
        self.graph_add_p = args.graph_add_p

        self.n_user_codes = self.user_code_num * self.user_code_size
        self.n_item_codes = self.item_code_num * self.item_code_size

        train_df = corpus.data_df['train']
        self._user_np = train_df['user_id'].to_numpy(dtype=np.int64)
        self._item_np = train_df['item_id'].to_numpy(dtype=np.int64)

        # Embeddings
        self.user_embedding = nn.Embedding(self.user_num, self.emb_size)
        self.item_embedding = nn.Embedding(self.item_num, self.emb_size)
        self.user_code_embedding = nn.Embedding(self.n_user_codes, self.emb_size)
        self.item_code_embedding = nn.Embedding(self.n_item_codes, self.emb_size)
        self.dropout = nn.Dropout(self.drop_p)

        # Quantizers
        if self.vq_type.lower() == 'rq':
            self.user_vq = ResidualVectorQuantizer(
                codebook_num=self.user_code_num,
                codebook_size=self.user_code_size,
                codebook_dim=self.emb_size,
                dist=self.code_dist,
                tau=self.code_dist_tau,
                vq_ema=self.vq_ema,
            )
            self.item_vq = ResidualVectorQuantizer(
                codebook_num=self.item_code_num,
                codebook_size=self.item_code_size,
                codebook_dim=self.emb_size,
                dist=self.code_dist,
                tau=self.code_dist_tau,
                vq_ema=self.vq_ema,
            )
        elif self.vq_type.lower() == 'pq':
            assert self.emb_size % self.user_code_num == 0
            assert self.emb_size % self.item_code_num == 0
            self.user_vq = ProductVectorQuantizer(
                codebook_num=self.user_code_num,
                codebook_size=self.user_code_size,
                codebook_dim=self.emb_size // self.user_code_num,
                dist=self.code_dist,
                tau=self.code_dist_tau,
                vq_ema=self.vq_ema,
            )
            self.item_vq = ProductVectorQuantizer(
                codebook_num=self.item_code_num,
                codebook_size=self.item_code_size,
                codebook_dim=self.emb_size // self.item_code_num,
                dist=self.code_dist,
                tau=self.code_dist_tau,
                vq_ema=self.vq_ema,
            )
        else:
            raise ValueError('Unsupported vq_type: {}'.format(self.vq_type))

        # Graph structures
        self.base_norm_adj = self._build_base_graph().to(self.device)
        self.aug_norm_adj_1, self.aug_norm_adj_2 = self._build_aug_graph(aug_type=2)
        self.aug_norm_adj_1 = self.aug_norm_adj_1.to(self.device)
        self.aug_norm_adj_2 = self.aug_norm_adj_2.to(self.device)

        self.code_similar_users: List[List[int]] = [[] for _ in range(self.user_num)]
        self.code_similar_items: List[List[int]] = [[] for _ in range(self.item_num)]

        self.epoch_num = 0
        self.apply(self.init_weights)

    # --------------------------- graph builders ---------------------------
    def _build_sparse_norm(self, row: torch.Tensor, col: torch.Tensor, num_nodes: int) -> torch.Tensor:
        device = self.device
        row = row.to(device)
        col = col.to(device)
        values = torch.ones(row.size(0), device=device)
        degree = torch.zeros(num_nodes, device=device).scatter_add(0, row, values)
        degree = torch.clamp(degree, min=1e-10)
        norm = values / torch.sqrt(degree[row] * degree[col])
        indices = torch.stack([row, col], dim=0)
        return torch.sparse_coo_tensor(indices, norm, (num_nodes, num_nodes)).coalesce()

    def _build_base_graph(self) -> torch.Tensor:
        num_nodes = self.user_num + self.item_num
        row = torch.from_numpy(self._user_np)
        col = torch.from_numpy(self._item_np) + self.user_num
        row_all = torch.cat([row, col])
        col_all = torch.cat([col, row])
        return self._build_sparse_norm(row_all, col_all, num_nodes)

    def _build_aug_graph(
        self,
        all_user_codes: np.ndarray = None,
        all_item_codes: np.ndarray = None,
        aug_type: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if all_user_codes is None or all_item_codes is None:
            assert aug_type == 2

        row = self._user_np
        col = self._item_np
        all_idx = np.arange(len(row))

        if aug_type == 0:
            aug_num = int(len(all_idx) * self.graph_replace_p)
            user_aug_idx = np.random.choice(len(row), aug_num, replace=False)
            item_aug_idx = np.random.choice(len(col), aug_num, replace=False)
            keep_idx = list(set(all_idx) - set(user_aug_idx) - set(item_aug_idx))
        elif aug_type == 1:
            keep_idx = all_idx
            aug_num = int(len(all_idx) * self.graph_add_p)
            user_aug_idx = np.random.choice(len(row), aug_num, replace=False)
            item_aug_idx = np.random.choice(len(col), aug_num, replace=False)
        else:
            keep_idx = all_idx
            user_aug_idx, item_aug_idx = [], []

        keep_row = row[keep_idx]
        keep_col = col[keep_idx] + self.user_num + self.n_user_codes

        # Vectorized augmented edges construction
        aug_inter_row = np.array([], dtype=np.int64)
        aug_inter_col = np.array([], dtype=np.int64)
        if aug_type in [0, 1]:
            # user → item_codes edges
            aug_row_user = row[user_aug_idx]
            aug_col_user = col[user_aug_idx]
            if aug_row_user.size > 0:
                item_codes_mat = all_item_codes[aug_col_user] + (self.user_num + self.n_user_codes + self.item_num)
                h_item = item_codes_mat.shape[1]
                u_repeat = np.repeat(aug_row_user, h_item)
                i_codes_flat = item_codes_mat.reshape(-1)
                aug_inter_row = u_repeat
                aug_inter_col = i_codes_flat

            # user_codes → item edges
            aug_row_item = row[item_aug_idx]
            aug_col_item = col[item_aug_idx]
            if aug_row_item.size > 0:
                user_codes_mat = all_user_codes[aug_row_item] + self.user_num
                h_user = user_codes_mat.shape[1]
                target_items = aug_col_item + self.user_num + self.n_user_codes
                i_repeat = np.repeat(target_items, h_user)
                u_codes_flat = user_codes_mat.reshape(-1)
                if aug_inter_row.size == 0:
                    aug_inter_row = u_codes_flat
                    aug_inter_col = i_repeat
                else:
                    aug_inter_row = np.concatenate([aug_inter_row, u_codes_flat])
                    aug_inter_col = np.concatenate([aug_inter_col, i_repeat])

        # Merge kept edges and augmented edges
        if aug_inter_row.size == 0:
            all_row = keep_row
            all_col = keep_col
        else:
            all_row = np.concatenate([keep_row, aug_inter_row])
            all_col = np.concatenate([keep_col, aug_inter_col])

        edge_row = np.concatenate([all_row, all_col])
        edge_col = np.concatenate([all_col, all_row])

        num_nodes = self.user_num + self.n_user_codes + self.item_num + self.n_item_codes
        edge_row_t = torch.from_numpy(edge_row.astype(np.int64))
        edge_col_t = torch.from_numpy(edge_col.astype(np.int64))
        adj = self._build_sparse_norm(edge_row_t, edge_col_t, num_nodes)
        return adj, adj

    # --------------------------- propagation ---------------------------
    def _propagate(self, norm_adj: torch.Tensor, embeddings: torch.Tensor, drop: bool = False) -> torch.Tensor:
        outputs = []
        x = embeddings
        for _ in range(self.n_layers):
            if drop and self.drop_p > 0:
                x = self.dropout(x)
            x = torch.sparse.mm(norm_adj, x)
            outputs.append(x)
        return torch.stack(outputs, dim=1).mean(dim=1)

    def _get_main_embeddings(self, drop: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        base_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_embeddings = self._propagate(self.base_norm_adj, base_emb, drop=drop)

        user_all = all_embeddings[: self.user_num]
        item_all = all_embeddings[self.user_num :]

        # Apply VQ mixing for final embeddings: 0.8 * original + 0.2 * quantized residual
        if not self.training or self.current_epoch >= 40:  # Only apply VQ after extended warmup
            # Quantize user embeddings
            user_vq, _, _ = self.user_vq(user_all)
            user_all = 0.8 * user_all + 0.2 * user_vq

            # Quantize item embeddings
            item_vq, _, _ = self.item_vq(item_all)
            item_all = 0.8 * item_all + 0.2 * item_vq

        return user_all, item_all

    def _get_aug_embeddings(self, norm_adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        aug_emb = torch.cat(
            [
                self.user_embedding.weight,
                self.user_code_embedding.weight,
                self.item_embedding.weight,
                self.item_code_embedding.weight,
            ],
            dim=0,
        )
        all_embeddings = self._propagate(norm_adj, aug_emb, drop=True)
        user_all = all_embeddings[: self.user_num + self.n_user_codes]
        item_all = all_embeddings[self.user_num + self.n_user_codes :]
        return user_all, item_all

    # --------------------------- quantization ---------------------------
    def emb_quantize(self, x: torch.Tensor, vq_layer) -> Tuple[torch.Tensor, torch.Tensor]:
        x_detached = x.detach()
        x_q, mean_com_loss, codes = vq_layer(x_detached)

        if self.code_dist.lower() == 'l2':
            recon_loss = F.mse_loss(x_q, x_detached)
        elif self.code_dist.lower() == 'cos':
            recon_scores = torch.matmul(
                F.normalize(x_q, dim=-1), F.normalize(x_detached, dim=-1).t()
            ) / self.code_dist_tau
            recon_labels = torch.arange(x_detached.size(0), dtype=torch.long, device=x.device)
            recon_loss = F.cross_entropy(recon_scores, recon_labels)
        else:
            raise ValueError('Unsupported code_dist: {}'.format(self.code_dist))

        loss = recon_loss + mean_com_loss
        return loss, codes

    @torch.no_grad()
    def _get_all_codes(self) -> Tuple[np.ndarray, np.ndarray]:
        user_all, item_all = self._get_main_embeddings(drop=False)
        self.user_vq.eval()
        self.item_vq.eval()

        all_user_codes = []
        start = 0
        while start < self.user_num:
            batch_emb = user_all[start : start + self.code_batch_size]
            _, _, codes = self.user_vq(batch_emb)
            all_user_codes.append(codes)
            start += self.code_batch_size
        all_user_codes = torch.cat(all_user_codes, dim=0)
        user_offset = torch.arange(self.user_code_num, device=self.device) * self.user_code_size
        all_user_codes = (all_user_codes + user_offset.unsqueeze(0)).cpu().numpy()

        all_item_codes = []
        start = 0
        while start < self.item_num:
            batch_emb = item_all[start : start + self.code_batch_size]
            _, _, codes = self.item_vq(batch_emb)
            all_item_codes.append(codes)
            start += self.code_batch_size
        all_item_codes = torch.cat(all_item_codes, dim=0)
        item_offset = torch.arange(self.item_code_num, device=self.device) * self.item_code_size
        all_item_codes = (all_item_codes + item_offset.unsqueeze(0)).cpu().numpy()

        return all_user_codes, all_item_codes

    # --------------------------- losses ---------------------------
    def calculate_cl_loss(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        assert x1.size(0) == x2.size(0)
        x1 = F.normalize(x1, dim=-1)
        x2 = F.normalize(x2, dim=-1)

        sim_12 = torch.mm(x1, x2.t())
        sim_21 = sim_12.t()
        sim_11 = torch.mm(x1, x1.t())
        sim_22 = torch.mm(x2, x2.t())

        sim_12 = torch.exp(sim_12 / self.cl_tau)
        sim_21 = torch.exp(sim_21 / self.cl_tau)
        sim_11 = torch.exp(sim_11 / self.cl_tau)
        sim_22 = torch.exp(sim_22 / self.cl_tau)

        loss_12 = -torch.log(sim_12.diag() / (sim_12.sum(1) + sim_11.sum(1) - sim_11.diag()))
        loss_21 = -torch.log(sim_21.diag() / (sim_21.sum(1) + sim_22.sum(1) - sim_22.diag()))
        return 0.5 * (loss_12 + loss_21).mean()

    # --------------------------- forward / loss ---------------------------
    def forward(self, feed_dict):
        self.check_list = []
        user_ids = feed_dict['user_id']
        item_ids = feed_dict['item_id']
        pos_items = item_ids[:, 0]

        drop_flag = self.training and self.drop_fwd
        user_all, item_all = self._get_main_embeddings(drop=drop_flag)
        u_embed = user_all[user_ids]
        i_embed = item_all[item_ids]

        prediction = (u_embed[:, None, :] * i_embed).sum(dim=-1)

        out_dict = {
            'prediction': prediction.view(feed_dict['batch_size'], -1),
            'user_all': user_all,
            'item_all': item_all,
            'user_ids': user_ids,
            'pos_items': pos_items,
            'neg_items': item_ids[:, 1:],
            'phase': feed_dict['phase'],
        }

        # Store original embeddings for VQ loss calculation
        base_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_embeddings_orig = self._propagate(self.base_norm_adj, base_emb, drop=drop_flag)
        user_all_orig = all_embeddings_orig[: self.user_num]
        item_all_orig = all_embeddings_orig[self.user_num :]
        out_dict['user_all_orig'] = user_all_orig
        out_dict['item_all_orig'] = item_all_orig

        if 'aug_user_id' in feed_dict:
            out_dict['aug_user_id'] = feed_dict['aug_user_id']
            out_dict['aug_item_id'] = feed_dict['aug_item_id']

        return out_dict

    def loss(self, out_dict: dict) -> torch.Tensor:
        predictions = out_dict['prediction']
        pos_pred, neg_pred = predictions[:, 0], predictions[:, 1:]
        neg_softmax = (neg_pred - neg_pred.max()).softmax(dim=1)
        bpr_loss = -(((pos_pred[:, None] - neg_pred).sigmoid() * neg_softmax).sum(dim=1)).clamp(min=1e-8, max=1 - 1e-8).log().mean()

        user_ids = out_dict['user_ids']
        pos_items = out_dict['pos_items']
        neg_items = out_dict['neg_items'][:, 0]

        u_ego = self.user_embedding(user_ids)
        pos_ego = self.item_embedding(pos_items)
        neg_ego = self.item_embedding(neg_items)
        reg_loss = (u_ego.pow(2).sum(dim=1) + pos_ego.pow(2).sum(dim=1) + neg_ego.pow(2).sum(dim=1))
        if self.require_pow:
            reg_loss = reg_loss.mean()
        else:
            reg_loss = reg_loss.sqrt().mean()

        # Extended warmup mechanism: first 40 epochs only BPR + regularization (stable version)
        current_epoch = getattr(self, 'current_epoch', 0)

        total_loss = bpr_loss + self.reg_weight * reg_loss

        # Add VQ and contrastive losses after extended warmup
        if current_epoch >= 40:
            unique_user = torch.unique(user_ids, sorted=True)
            unique_item = torch.unique(pos_items, sorted=True)
            vq_user_loss, _ = self.emb_quantize(out_dict['user_all_orig'][unique_user], self.user_vq)
            vq_item_loss, _ = self.emb_quantize(out_dict['item_all_orig'][unique_item], self.item_vq)
            vq_loss = vq_user_loss + vq_item_loss

            user_aug1, item_aug1 = self._get_aug_embeddings(self.aug_norm_adj_1)
            user_aug2, item_aug2 = self._get_aug_embeddings(self.aug_norm_adj_2)
            u_x1, u_x2 = user_aug1[user_ids], user_aug2[user_ids]
            i_x1, i_x2 = item_aug1[pos_items], item_aug2[pos_items]
            cl_loss = self.calculate_cl_loss(u_x1, u_x2) + self.calculate_cl_loss(i_x1, i_x2)

            if self.sim_cl_weight > 0 and 'aug_user_id' in out_dict:
                u_x3 = out_dict['user_all'][out_dict['aug_user_id']]
                i_x3 = out_dict['item_all'][out_dict['aug_item_id']]
                sim_cl1 = self.calculate_cl_loss(u_x1, u_x3) + self.calculate_cl_loss(i_x1, i_x3)
                sim_cl2 = self.calculate_cl_loss(u_x2, u_x3) + self.calculate_cl_loss(i_x2, i_x3)
                sim_cl_loss = 0.5 * (sim_cl1 + sim_cl2)
            else:
                sim_cl_loss = torch.zeros(1, device=self.device)

            total_loss = total_loss + self.vq_loss_weight * vq_loss
            total_loss = total_loss + self.cl_weight * cl_loss
            total_loss = total_loss + self.sim_cl_weight * sim_cl_loss

        return total_loss

    # --------------------------- augmentation controller ---------------------------
    def refresh_aug_graph(self):
        if self.epoch_num < self.data_aug_delay:
            self.epoch_num += 1
            return

        all_user_codes, all_item_codes = self._get_all_codes()

        if self.sim_cl_weight > 0:
            self.code_similar_users = self._get_similar_entities(all_user_codes, self.user_code_num)
            self.code_similar_items = self._get_similar_entities(all_item_codes, self.item_code_num)

        aug1_type, aug2_type = random.choices([0, 1], k=2)
        self.aug_norm_adj_1, _ = self._build_aug_graph(all_user_codes, all_item_codes, aug_type=aug1_type)
        self.aug_norm_adj_2, _ = self._build_aug_graph(all_user_codes, all_item_codes, aug_type=aug2_type)
        self.aug_norm_adj_1 = self.aug_norm_adj_1.to(self.device)
        self.aug_norm_adj_2 = self.aug_norm_adj_2.to(self.device)
        self.epoch_num += 1

    @staticmethod
    def _get_similar_entities(all_codes: np.ndarray, code_num: int) -> List[List[int]]:
        # Inverted index over codes: build postings without O(N^2) matrices
        n, l = all_codes.shape[0], all_codes.shape[1]
        flat_codes = all_codes.reshape(-1)
        ents = np.repeat(np.arange(n, dtype=np.int64), l)
        order = np.argsort(flat_codes, kind='mergesort')
        flat_sorted = flat_codes[order]
        ents_sorted = ents[order]
        unique_codes, starts = np.unique(flat_sorted, return_index=True)
        ends = np.append(starts[1:], flat_sorted.size)

        def postings(code_vals: np.ndarray) -> np.ndarray:
            idxs = np.searchsorted(unique_codes, code_vals)
            segs = [ents_sorted[starts[i]:ends[i]] for i in idxs]
            if len(segs) == 1:
                return segs[0]
            return np.concatenate(segs)

        similar: List[List[int]] = [[] for _ in range(n)]
        for e in range(n):
            post = postings(all_codes[e])
            cnt = np.bincount(post, minlength=n)
            cnt[e] = 0  # exclude self
            idx = np.where(cnt >= code_num - 1)[0]
            similar[e] = idx.tolist()
        return similar

    # --------------------------- dataset ---------------------------
    class Dataset(GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            feed_dict = super()._get_feed_dict(index)
            if self.phase == 'train' and self.model.sim_cl_weight > 0:
                u = feed_dict['user_id']
                pos_item = feed_dict['item_id'][0]
                aug_user = random.choice(self.model.code_similar_users[u]) if len(self.model.code_similar_users[u]) > 0 else u
                aug_item = random.choice(self.model.code_similar_items[pos_item]) if len(self.model.code_similar_items[pos_item]) > 0 else pos_item
                feed_dict['aug_user_id'] = aug_user
                feed_dict['aug_item_id'] = aug_item
            return feed_dict

        def actions_before_epoch(self):
            super().actions_before_epoch()
            if self.phase == 'train':
                self.model.refresh_aug_graph()


# --------------------------- quantizer modules ---------------------------


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, codebook_num, codebook_size, codebook_dim, dist='cos', tau=0.2, vq_ema=False):
        super().__init__()
        self.codebook_num = codebook_num
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.dist = dist
        self.tau = tau
        self.vq_ema = vq_ema

        if self.vq_ema:
            self.vq_layers = nn.ModuleList(
                [EMAVectorQuantizer(codebook_size, codebook_dim, dist=dist, tau=tau) for _ in range(codebook_num)]
            )
        else:
            self.vq_layers = nn.ModuleList(
                [VectorQuantizer(codebook_size, codebook_dim, dist=dist, tau=tau) for _ in range(codebook_num)]
            )

    def forward(self, x):
        all_losses, all_codes = [], []
        x_q = 0
        residual = x
        for quantizer in self.vq_layers:
            x_res, com_loss, codes = quantizer(residual)
            residual = residual - x_res
            x_q = x_q + x_res
            all_losses.append(com_loss)
            all_codes.append(codes)
        mean_com_loss = torch.stack(all_losses).mean()
        all_codes = torch.stack(all_codes, dim=-1)
        return x_q, mean_com_loss, all_codes


class ProductVectorQuantizer(nn.Module):
    def __init__(self, codebook_num, codebook_size, codebook_dim, dist='cos', tau=0.2, vq_ema=False):
        super().__init__()
        self.codebook_num = codebook_num
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.dist = dist
        self.tau = tau
        self.vq_ema = vq_ema

        if self.vq_ema:
            self.vq_layers = nn.ModuleList(
                [EMAVectorQuantizer(codebook_size, codebook_dim, dist=dist, tau=tau) for _ in range(codebook_num)]
            )
        else:
            self.vq_layers = nn.ModuleList(
                [VectorQuantizer(codebook_size, codebook_dim, dist=dist, tau=tau) for _ in range(codebook_num)]
            )

    def forward(self, x):
        all_losses, all_codes, all_xq = [], [], []
        chunks = torch.chunk(x, self.codebook_num, dim=-1)
        for emb, quantizer in zip(chunks, self.vq_layers):
            x_q, com_loss, codes = quantizer(emb)
            all_xq.append(x_q)
            all_losses.append(com_loss)
            all_codes.append(codes)
        all_xq = torch.cat(all_xq, dim=-1)
        mean_com_loss = torch.stack(all_losses).mean()
        all_codes = torch.stack(all_codes, dim=-1)
        return all_xq, mean_com_loss, all_codes


def _replace_nan(x: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isnan(x), torch.zeros_like(x), x)


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size, codebook_dim, dist='cos', tau=0.2, sk_epsilon=0.005, sk_iters=3):
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.dist = dist
        self.tau = tau
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters

        self.embedding = nn.Embedding(self.codebook_size, self.codebook_dim)
        self.initted = False
        nn.init.zeros_(self.embedding.weight)

    def forward(self, x):
        latent = x.view(-1, self.codebook_dim)
        if not self.initted and self.training:
            self._init_emb(latent)

        if self.dist.lower() == 'l2':
            d = (
                torch.sum(latent ** 2, dim=1, keepdim=True)
                + torch.sum(self.embedding.weight ** 2, dim=1, keepdim=True).t()
                - 2 * torch.matmul(latent, self.embedding.weight.t())
            )
        elif self.dist.lower() == 'cos':
            cos_sim = torch.matmul(F.normalize(latent, dim=-1), F.normalize(self.embedding.weight, dim=-1).t())
            d = (1 - cos_sim) / self.tau
        else:
            raise ValueError('Unsupported distance: {}'.format(self.dist))

        if self.sk_epsilon > 0 and self.training:
            d_norm = self._center_distance(d).double()
            q = _sinkhorn_algorithm(d_norm, self.sk_epsilon, self.sk_iters)
            indices = torch.argmax(q, dim=-1)
        else:
            indices = torch.argmin(d, dim=-1)

        x_q = self.embedding(indices).view(x.shape)

        if self.dist.lower() == 'l2':
            loss = F.mse_loss(x_q, x.detach())
        elif self.dist.lower() == 'cos':
            loss = F.cross_entropy(cos_sim / self.tau, indices.detach())
        else:
            raise ValueError('Unsupported distance: {}'.format(self.dist))

        x_q = x + (x_q - x).detach()
        indices = indices.view(x.shape[:-1])
        return x_q, loss, indices

    def _init_emb(self, data: torch.Tensor):
        centers = _kmeans(data, self.codebook_size)
        self.embedding.weight.data.copy_(centers)
        self.initted = True

    @staticmethod
    def _center_distance(distances: torch.Tensor) -> torch.Tensor:
        distances = _replace_nan(distances)
        max_d = distances.max()
        min_d = distances.min()
        middle = (max_d + min_d) / 2
        amplitude = torch.clamp(max_d - middle + 1e-5, min=1e-5)
        return (distances - middle) / amplitude


class EMAVectorQuantizer(nn.Module):
    def __init__(
        self,
        codebook_size,
        codebook_dim,
        dist='cos',
        tau=0.2,
        sk_epsilon=0.005,
        sk_iters=3,
        decay=0.99,
        eps=1e-5,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.dist = dist
        self.tau = tau
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters
        self.decay = decay
        self.eps = eps

        embedding = torch.randn(self.codebook_size, self.codebook_dim)
        self.register_buffer('embedding', embedding)
        self.register_buffer('embedding_avg', embedding.clone())
        self.register_buffer('cluster_size', torch.ones(codebook_size))
        self.initted = False

    def forward(self, x):
        latent = x.view(-1, self.codebook_dim)
        if not self.initted and self.training:
            self._init_emb(latent)

        if self.dist.lower() == 'l2':
            d = (
                torch.sum(latent ** 2, dim=1, keepdim=True)
                + torch.sum(self.embedding ** 2, dim=1, keepdim=True).t()
                - 2 * torch.matmul(latent, self.embedding.t())
            )
        elif self.dist.lower() == 'cos':
            cos_sim = torch.matmul(F.normalize(latent, dim=-1), F.normalize(self.embedding, dim=-1).t())
            d = (1 - cos_sim) / self.tau
        else:
            raise ValueError('Unsupported distance: {}'.format(self.dist))

        if self.sk_epsilon > 0 and self.training:
            d_norm = self._center_distance(d).double()
            q = _sinkhorn_algorithm(d_norm, self.sk_epsilon, self.sk_iters)
            indices = torch.argmax(q, dim=-1)
        else:
            indices = torch.argmin(d, dim=-1)

        x_q = F.embedding(indices, self.embedding).view(x.shape)
        loss = torch.zeros(1, device=x.device)

        if self.training:
            one_hot = F.one_hot(indices, self.codebook_size).type(latent.dtype)
            embedding_sum = one_hot.t() @ latent
            self._moving_average(self.cluster_size, one_hot.sum(0), self.decay)
            self._moving_average(self.embedding_avg, embedding_sum, self.decay)
            n = self.cluster_size.sum()
            weights = self._laplace_smoothing(self.cluster_size, self.codebook_size, self.eps) * n
            embedding_normalized = self.embedding_avg / weights.unsqueeze(1)
            self.embedding.data.copy_(embedding_normalized)

        x_q = x + (x_q - x).detach()
        indices = indices.view(x.shape[:-1])
        return x_q, loss, indices

    def _init_emb(self, data: torch.Tensor):
        centers = _kmeans(data, self.codebook_size)
        self.embedding.data.copy_(centers)
        self.embedding_avg.data.copy_(centers)
        self.initted = True

    @staticmethod
    def _moving_average(moving_avg: torch.Tensor, new: torch.Tensor, decay: float):
        moving_avg.data.mul_(decay).add_(new, alpha=1 - decay)

    @staticmethod
    def _laplace_smoothing(x: torch.Tensor, n_categories: int, eps: float = 1e-5):
        return (x + eps) / (x.sum() + n_categories * eps)

    @staticmethod
    def _center_distance(distances: torch.Tensor) -> torch.Tensor:
        distances = _replace_nan(distances)
        max_d = distances.max()
        min_d = distances.min()
        middle = (max_d + min_d) / 2
        amplitude = torch.clamp(max_d - middle + 1e-5, min=1e-5)
        return (distances - middle) / amplitude


def _kmeans(samples: torch.Tensor, num_clusters: int) -> torch.Tensor:
    from sklearn.cluster import KMeans

    x = samples.detach().cpu().numpy()
    cluster = KMeans(n_clusters=num_clusters).fit(x)
    centers = torch.from_numpy(cluster.cluster_centers_).to(samples.device)
    return centers


def _sinkhorn_algorithm(distances: torch.Tensor, epsilon: float, sinkhorn_iterations: int) -> torch.Tensor:
    q = torch.exp(-distances / epsilon).t()
    q = q / torch.clamp(q.sum(), min=1e-5)
    k = q.size(0)
    b = q.size(1)
    for _ in range(sinkhorn_iterations):
        q = q / torch.sum(q, dim=1, keepdim=True)
        q = q / k
        q = q / torch.sum(q, dim=0, keepdim=True)
        q = q / b
    q = q * b
    return q.t()
