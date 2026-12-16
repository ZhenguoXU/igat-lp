"""IGAT encoder and cosine decoder. Inputs use the PyTorch [2, E] edge convention."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OptimizedDegreeCentrality(nn.Module):
    """优化的度中心性计算"""

    def __init__(self):
        super(OptimizedDegreeCentrality, self).__init__()
        self.cached_centrality = None
        self.cached_edge_index = None

    def compute_degree_centrality(self, edge_index, num_nodes):
        # 直接计算度而不构建完整图
        degrees = torch.bincount(edge_index.reshape(-1), minlength=num_nodes).float()
        if num_nodes > 1:
            # 标准化
            degrees = degrees / (num_nodes - 1)
        return degrees

    def _check_cache(self, edge_index):
        """检查缓存是否有效"""
        if self.cached_edge_index is None:
            return False
        return torch.equal(edge_index, self.cached_edge_index)

    def forward(self, x, edge_index):
        """
        返回度中心性作为单一特征
        注意：x参数保留但不使用，仅为保持接口一致
        """
        num_nodes = x.size(0)

        # 使用缓存
        if self._check_cache(edge_index) and self.cached_centrality.shape[0] == num_nodes:
            degree_centrality = self.cached_centrality
        else:
            # 计算度中心性
            degree_centrality = self.compute_degree_centrality(edge_index, num_nodes).to(x.device)
            # 更新缓存
            self.cached_edge_index = edge_index.clone()
            self.cached_centrality = degree_centrality

        # 返回度中心性作为额外特征，形状为 [num_nodes, 1]
        return degree_centrality.unsqueeze(1)


class OptimizedHITS(nn.Module):
    """优化的HITS算法实现"""

    def __init__(self, max_iter=100, tol=1e-8):
        super(OptimizedHITS, self).__init__()
        self.max_iter = max_iter
        self.tol = tol
        self.cached_hub_scores = None
        self.cached_edge_index = None

    def _check_cache(self, edge_index):
        """检查缓存是否有效"""
        if self.cached_edge_index is None:
            return False
        return torch.equal(edge_index, self.cached_edge_index)

    def _compute_hits_efficient(self, edge_index, num_nodes):
        """使用稀疏矩阵的HITS算法"""
        device = edge_index.device

        # 处理空图情况
        if num_nodes == 0 or edge_index.size(1) == 0:
            return torch.zeros(num_nodes, device=device, dtype=torch.float32)

        # 创建稀疏邻接矩阵
        indices = edge_index
        values = torch.ones(indices.size(1), device=device)
        adj_sparse = torch.sparse_coo_tensor(
            indices, values, (num_nodes, num_nodes), dtype=torch.float32, device=device
        ).coalesce()

        # 转置矩阵
        adj_sparse_t = adj_sparse.transpose(0, 1).coalesce()

        # 初始化hub分数
        hubs = torch.ones(num_nodes, device=device, dtype=torch.float32) / num_nodes

        # HITS迭代
        converged = False
        for iter_idx in range(self.max_iter):
            if converged:
                break

            old_hubs = hubs.clone()

            # Authority更新
            authorities = torch.sparse.mm(adj_sparse_t, hubs.unsqueeze(1)).squeeze(1)
            norm_factor = torch.linalg.norm(authorities) + 1e-10
            authorities = authorities / norm_factor

            # Hub更新
            hubs = torch.sparse.mm(adj_sparse, authorities.unsqueeze(1)).squeeze(1)
            norm_factor = torch.linalg.norm(hubs) + 1e-10
            hubs = hubs / norm_factor

            # 收敛检查
            if torch.sum(torch.abs(hubs - old_hubs)) < self.tol:
                converged = True

        return hubs

    def forward(self, x, edge_index):
        """
        返回hub分数作为单一特征
        注意：x参数保留但不使用，仅为保持接口一致
        """
        num_nodes = x.size(0)

        # 使用缓存
        if self._check_cache(edge_index) and self.cached_hub_scores.shape[0] == num_nodes:
            hub_scores = self.cached_hub_scores
        else:
            # 计算HITS分数
            hub_scores = self._compute_hits_efficient(edge_index, num_nodes)
            # 更新缓存
            self.cached_edge_index = edge_index.clone()
            self.cached_hub_scores = hub_scores

        # 返回hub分数作为额外特征，形状为 [num_nodes, 1]
        return hub_scores.unsqueeze(1)


class StructuralOnlyLOGModel(nn.Module):
    """仅使用结构特征的局部-全局特征提取模型，带特征标准化"""

    def __init__(self, out_features):
        super(StructuralOnlyLOGModel, self).__init__()
        # 持久化特征提取器
        self.local_info_extractor = OptimizedDegreeCentrality()
        self.global_info_extractor = OptimizedHITS()

        # 特征变换：从1维映射到out_features维
        self.W1 = nn.Linear(1, out_features)  # 局部特征变换
        self.W2 = nn.Linear(1, out_features)  # 全局特征变换

        # 添加批归一化层进行特征标准化
        self.bn_local = nn.BatchNorm1d(1)
        self.bn_global = nn.BatchNorm1d(1)
        self.bn_output = nn.BatchNorm1d(out_features)

        # 可选：添加一个组合层来学习局部和全局特征的交互
        self.combination_layer = nn.Linear(out_features * 2, out_features)
        self.use_combination = True  # 可以设置为False来使用简单相加

    def forward(self, x, edge_index):
        """
        x: 节点特征矩阵（保留参数但不使用其内容，仅用于获取节点数）
        edge_index: 边索引
        """
        # 提取局部和全局特征
        local_info = self.local_info_extractor(x, edge_index)  # [N, 1]
        global_info = self.global_info_extractor(x, edge_index)  # [N, 1]

        # 特征标准化（批归一化）
        # 注意：对于单维特征，如果批次太小可能会有问题
        if local_info.size(0) > 1:
            local_info = self.bn_local(local_info)
            global_info = self.bn_global(global_info)
        else:
            # 对于单节点情况，使用简单的标准化
            local_info = (local_info - local_info.mean()) / (local_info.std(unbiased=False) + 1e-8)
            global_info = (global_info - global_info.mean()) / (
                global_info.std(unbiased=False) + 1e-8
            )

        # 特征变换
        local_transformed = self.W1(local_info)  # [N, out_features]
        global_transformed = self.W2(global_info)  # [N, out_features]

        if self.use_combination:
            # 学习局部和全局特征的组合
            combined = torch.cat([local_transformed, global_transformed], dim=1)
            combined_info = self.combination_layer(combined)
        else:
            # 简单相加
            combined_info = local_transformed + global_transformed

        # 输出标准化
        if combined_info.size(0) > 1 and combined_info.size(1) > 1:
            combined_info = self.bn_output(combined_info)

        return combined_info


class KeyNeighborGATLayer(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_rate, alpha, beta):
        super(KeyNeighborGATLayer, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.alpha = alpha
        self.beta = beta
        self.W_node = nn.Parameter(torch.empty(size=(in_channels, out_channels)))
        self.att = nn.Parameter(torch.empty(size=(1, out_channels * 2)))
        self.linear_transform = nn.Linear(out_channels * 2, out_channels)
        self._init_parameters()

        # 残差连接
        self.residual = True
        if in_channels != out_channels:
            self.residual_proj = nn.Linear(in_channels, out_channels)

        # 缓存
        self.cached_neighbors = None
        self.cached_edge_index = None

    def _init_parameters(self):
        nn.init.kaiming_uniform_(self.W_node, nonlinearity="relu")
        nn.init.xavier_uniform_(self.att)

    def _check_cache(self, edge_index):
        if self.cached_edge_index is None:
            return False
        return torch.equal(edge_index, self.cached_edge_index)

    def select_important_neighbors(
        self, similarities, neighbor_indices, target_ratio=0.85, relative_threshold=0.5, min_k=2
    ):
        """基于累积贡献选择关键邻居（论文3.3节）"""
        if not similarities or not neighbor_indices:
            return []

        max_neighbors = len(neighbor_indices)
        min_k = min(min_k, max_neighbors)

        device = self.W_node.device
        sim_tensor = torch.tensor(similarities, device=device)

        # 检查相似度总和
        total_sim = sim_tensor.sum().item()
        if total_sim <= 0:
            return [neighbor_indices[i] for i in range(min_k)]

        # 计算相对阈值
        max_sim = sim_tensor.max().item()
        threshold = max_sim * relative_threshold

        # 找出满足阈值的邻居
        valid_mask = sim_tensor >= threshold

        if not valid_mask.any():
            # 选择相似度最高的min_k个
            if len(sim_tensor) <= min_k:
                return neighbor_indices
            else:
                _, top_indices = torch.topk(sim_tensor, min_k)
                return [neighbor_indices[idx.item()] for idx in top_indices]

        # 计算累积贡献
        sorted_indices = torch.argsort(sim_tensor, descending=True)
        sorted_sims = sim_tensor[sorted_indices]
        cumsum = torch.cumsum(sorted_sims, dim=0)
        cumulative_ratio = cumsum / total_sim

        # 找出累积贡献达到85%的位置
        target_mask = cumulative_ratio <= target_ratio
        if target_mask.any():
            cutoff_idx = torch.sum(target_mask).item()
            cutoff_idx = max(cutoff_idx, min_k)
            cutoff_idx = min(cutoff_idx, len(sorted_indices))
            selected_indices = sorted_indices[:cutoff_idx]
        else:
            selected_indices = sorted_indices[:min_k]

        selected_neighbors = [neighbor_indices[idx.item()] for idx in selected_indices]
        return selected_neighbors

    def _find_neighbors(self, edge_index):
        """构建邻居字典"""
        neighbors_dict = {}
        for src, tar in edge_index.t().tolist():
            if src != tar:  # 排除自环
                if src not in neighbors_dict:
                    neighbors_dict[src] = []
                if tar not in neighbors_dict[src]:
                    neighbors_dict[src].append(tar)
                if tar not in neighbors_dict:
                    neighbors_dict[tar] = []
                if src not in neighbors_dict[tar]:
                    neighbors_dict[tar].append(src)
        return neighbors_dict

    def _compute_similarities(self, features, neighbors_dict):
        """基于组合后的特征计算相似度（论文公式7）"""
        all_similarities = {}

        # 归一化特征用于相似度计算
        features_norm = F.normalize(features, p=2, dim=1)

        for node, neighbors in neighbors_dict.items():
            if not neighbors:
                continue

            # 计算余弦相似度
            node_feat = features_norm[node : node + 1]
            neighbor_feats = features_norm[neighbors]
            sims = torch.mm(node_feat, neighbor_feats.t()).squeeze()

            if len(neighbors) == 1:
                all_similarities[node] = [sims.item()]
            else:
                all_similarities[node] = sims.tolist()

        return all_similarities

    def _select_neighbors(self, integrated_sim, neighbors_dict, k):
        """固定K值的邻居选择（用于对比实验）"""
        topk_neighbors = {}
        for node, similarities in integrated_sim.items():
            neighbor_indices = neighbors_dict.get(node, [])
            if not neighbor_indices:
                topk_neighbors[node] = []
                continue

            sim_tensor = torch.tensor(similarities, device=self.W_node.device)
            if len(sim_tensor) <= k:
                topk_nodes = neighbor_indices
            else:
                _, indices = torch.topk(sim_tensor, k)
                topk_nodes = [neighbor_indices[idx.item()] for idx in indices]

            topk_neighbors[node] = topk_nodes
        return topk_neighbors

    def _select_neighbors_adaptive(self, similarities, neighbors_dict):
        """自适应邻居选择"""
        topk_neighbors = {}
        for node, sims in similarities.items():
            neighbor_indices = neighbors_dict.get(node, [])
            if not neighbor_indices:
                topk_neighbors[node] = []
                continue

            selected = self.select_important_neighbors(
                sims, neighbor_indices, target_ratio=0.85, relative_threshold=0.5, min_k=2
            )
            topk_neighbors[node] = selected

        return topk_neighbors

    def clear_cache(self):
        self.cached_neighbors = None
        self.cached_edge_index = None

    def forward(self, x, edge_index, k=5, explain=False, temperature=0.5, use_adaptive_k=True):
        """前向传播"""
        # Feature scores change after a parameter update, even with identical edges.
        combined_info = self.dropout(x @ self.W_node)
        if not self._check_cache(edge_index):
            self.cached_edge_index = edge_index.clone()
            self.cached_neighbors = self._find_neighbors(edge_index)
        neighbors_dict = self.cached_neighbors
        similarities = self._compute_similarities(combined_info.detach(), neighbors_dict)
        if use_adaptive_k:
            topk_neighbors = self._select_neighbors_adaptive(similarities, neighbors_dict)
        else:
            topk_neighbors = self._select_neighbors(similarities, neighbors_dict, k)

        # 注意力聚合
        all_hi = []
        all_attention_weights = []

        for i in range(x.size(0)):
            neighbors = topk_neighbors.get(i, [])
            if not neighbors:
                hi = combined_info[i]
                attention_weights = torch.tensor([], device=x.device)
            else:
                # 获取邻居特征
                neighbor_features = combined_info[neighbors]
                node_feature = combined_info[i].unsqueeze(0).expand_as(neighbor_features)

                # 计算注意力（论文公式2）
                concat_features = torch.cat([node_feature, neighbor_features], dim=-1)
                e = F.leaky_relu(
                    torch.matmul(concat_features, self.att.T).squeeze(), negative_slope=self.alpha
                )

                # 注意力权重
                if len(neighbors) == 1:
                    attention_weights = torch.ones(1, device=x.device)
                    h_agg = neighbor_features.squeeze(0)
                else:
                    attention_weights = F.softmax(e / temperature, dim=0)
                    h_agg = torch.sum(attention_weights.unsqueeze(1) * neighbor_features, dim=0)

                # 特征组合（论文公式11）
                combined_feature = torch.cat([combined_info[i], self.beta * h_agg], dim=-1)
                hi = self.linear_transform(combined_feature)

            all_hi.append(hi)
            all_attention_weights.append(attention_weights)

        # 堆叠所有节点的输出
        h_prime_node = torch.stack(all_hi)

        # 残差连接
        if self.residual:
            if h_prime_node.shape[-1] != x.shape[-1]:
                h_prime_node = h_prime_node + self.residual_proj(x)
            else:
                h_prime_node = h_prime_node + x

        h_prime_node = F.elu(h_prime_node)

        return h_prime_node, all_attention_weights, topk_neighbors


class IGAT(nn.Module):
    def __init__(
        self, in_channels, out_channels, dropout_rate, alpha, pos_prior=None, neg_prior=None
    ):
        """
        注意：in_channels参数保留但不使用，仅为保持接口兼容性
        模型内部使用的是结构特征（2维）
        """
        super(IGAT, self).__init__()
        # 使用仅结构特征的LOG模型
        self.log_layer = StructuralOnlyLOGModel(out_features=out_channels)
        self.gat_layer1 = KeyNeighborGATLayer(
            out_channels, out_channels, dropout_rate, alpha, beta=0.9
        )
        self.gat_layer2 = KeyNeighborGATLayer(
            out_channels, out_channels, dropout_rate, alpha, beta=0.9
        )

        self.pos_prior = pos_prior
        self.neg_prior = neg_prior

    def encode(self, x, edge_index, explain=False, temperature=0.5, use_adaptive_k=True):
        """编码器：生成节点嵌入"""
        # 注意：x仅用于获取节点数，不使用其特征内容

        # 特征提取（仅使用结构特征）
        structural_features = self.log_layer(x, edge_index)

        # 两层GAT
        h_prime_node, _, _ = self.gat_layer1(
            structural_features,
            edge_index,
            k=5,
            explain=explain,
            temperature=temperature,
            use_adaptive_k=use_adaptive_k,
        )

        h_prime_node, all_attention_weights, topk_neighbors = self.gat_layer2(
            h_prime_node,
            edge_index,
            k=5,
            explain=explain,
            temperature=temperature,
            use_adaptive_k=use_adaptive_k,
        )

        return h_prime_node, all_attention_weights, topk_neighbors

    def decode(self, h_prime_node, pos_edge_index, neg_edge_index):
        """解码器：计算链接预测分数 - 直接使用余弦相似度"""
        edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)

        # 获取边的两端节点特征
        h_src = h_prime_node[edge_index[0]]
        h_dst = h_prime_node[edge_index[1]]

        # 计算余弦相似度 - 直接作为logits，不进行概率映射
        cos_sim = F.cosine_similarity(h_src, h_dst, dim=-1)

        # Prior adjustment (如果提供)
        logits = cos_sim
        if self.pos_prior is not None and self.neg_prior is not None:
            device = h_prime_node.device
            log_pos_prior = torch.log(torch.tensor(self.pos_prior, device=device))
            log_neg_prior = torch.log(torch.tensor(self.neg_prior, device=device))
            logits = logits + log_pos_prior - log_neg_prior

        return logits

    def forward(self, x, pos_edge_index, neg_edge_index):
        """完整的前向传播"""
        # 确保所有输入在同一设备上
        device = x.device
        pos_edge_index = pos_edge_index.to(device)
        neg_edge_index = neg_edge_index.to(device)

        # 编码
        h_prime_node, all_attention_weights, topk_neighbors = self.encode(x, pos_edge_index)

        # 解码
        logits = self.decode(h_prime_node, pos_edge_index, neg_edge_index)

        return logits, h_prime_node, all_attention_weights, topk_neighbors
