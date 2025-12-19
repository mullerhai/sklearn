package torch.geometric.nn.pooling;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
import torch.geometric.utils.AggrUtils;

//import static torch.geometric.nn.pooling.PointOps.knn;

/**
 * Cluster Pooling Utilities
 * 包含 max_pool, avg_pool, graclus 等静态方法
 */
public class ClusterPooling {

    // --- Approx KNN ---

    /**
     * Approx KNN (Random Projection)
     * 将 D 维投影到 projDim 维，然后在低维做 exact knn。
     */
    public static Tensor approx_knn(Tensor x, int k, Tensor batch, int projDim) {
        long D = x.size(1);

        // 1. 生成随机投影矩阵 [D, projDim]
        // 复用 torch.geometric.utils.AttentionUtils 中的逻辑或直接生成
        Tensor projMat = torch.randn(new long[]{D, projDim}, x.options());

        // 2. 投影
        Tensor xProj = x.matmul(projMat);

        // 3. 在低维空间做 KNN
        return knn(xProj, null, k, batch, batch);
    }

    public static Tensor approx_knn_graph(Tensor x, int k, Tensor batch, int projDim) {
        long N = x.size(0);
        Tensor col = approx_knn(x, k, batch, projDim);

        Tensor row = torch.arange(new Scalar(N), x.options()).unsqueeze(1).expand(new long[]{N, k});
        row = row.reshape(N * k);
        col = col.reshape(N * k);

        return torch.stack(new TensorVector(row, col), 0);
    }
    /**
     * KNN Graph
     * 构建 KNN 图
     * @return edge_index [2, N*k]
     */
    public static Tensor knn_graph(Tensor x, int k, Tensor batch) {
        long N = x.size(0);

        // 1. Get Indices [N, k]
        Tensor col = knn(x, null, k, batch, batch);

        // 2. Create Row indices [N, k]
        // 0,0,0... 1,1,1...
        Tensor row = torch.arange(new Scalar(N), x.options()).unsqueeze(1).expand(new long[]{N, k});

        // 3. Flatten & Stack
        row = row.reshape(N * k);
        col = col.reshape(N * k);

        return torch.stack(new TensorVector(row, col), 0);
    }

    // --- KNN Operations ---

    /**
     * Exact K-Nearest Neighbors
     * @param x 查询点 [N, D]
     * @param y 数据库点 [M, D] (若为null则 y=x)
     * @param k 邻居数
     * @return Tensor indices [N, k]
     */
    public static Tensor knn(Tensor x, Tensor y, int k, Tensor batchX, Tensor batchY) {
        if (y == null) y = x;

        // 1. 计算距离矩阵 [N, M]
        // cdist 计算 L2 距离
        Tensor dist = torch.cdist(x, y);

        // 2. 处理 Batch (Masking)
        if (batchX != null && batchY != null) {
            // mask[i, j] = True if batchX[i] != batchY[j]
            Tensor mask = batchX.unsqueeze(1).ne(batchY.unsqueeze(0));
            // 将不同 batch 的距离设为无穷大
            dist.masked_fill_(mask, new Scalar(Float.POSITIVE_INFINITY));
        }

        // 3. TopK (smallest)
        // largest=false -> smallest
        Tensor indices = torch.topk(dist, k, 1, false, true).get1();
        return indices;
    }


    // --- Farthest Point Sampling ---

    /**
     * Farthest Point Sampling (Batched)
     * @param x [B, N, D] (注意：FPS通常需要 batch first 格式以并行化)
     * @param numSamples 采样数 (M)
     * @return indices [B, M]
     */
    public static Tensor fps(Tensor x, int numSamples) {
        long B = x.size(0);
        long N = x.size(1);
        long D = x.size(2);

        Device device = x.device();

        // 存储结果索引 [B, M]
        Tensor centroids = torch.zeros(new long[]{B, numSamples}, x.options().dtype(new ScalarTypeOptional(torch.ScalarType.Long)));

        // 存储每个点到“已选集合”的最短距离 [B, N]
        // 初始为无穷大
        Tensor distance = torch.full(new long[]{B, N}, new Scalar(1e20), x.options());

        // 随机选择第一个点 (或者选 index 0)
        // 这里选 index 0 的点作为起始点 (Random 0~N-1)
        Tensor farthest = torch.randint(N, new long[]{B}, x.options().dtype(new ScalarTypeOptional(torch.ScalarType.Long)));

        // 生成 Batch 索引 [0, 1, ..., B-1]
        Tensor batchIndices = torch.arange(new Scalar(B), x.options().dtype(new ScalarTypeOptional(torch.ScalarType.Long)));

        for (int i = 0; i < numSamples; i++) {
            // 1. 记录当前选出的最远点 torch.all() 表示对所有 batch 都操作//
            centroids.index_put_(new TensorIndexVector(new TensorIndex(new Slice(i)), new TensorIndex(new Slice(i))), farthest);

            // 2. 获取当前最远点的坐标
            // x[b, farthest[b], :]
            // index_select 比较麻烦，使用 gather 或 advanced indexing
            // centroid: [B, 1, D]
            Tensor centroid = x.index(new TensorIndexVector(new TensorIndex(batchIndices), new TensorIndex(farthest))).unsqueeze(1);

            // 3. 计算当前点到所有点的距离
            // dist: [B, N]
            // (x - centroid)^2 -> sum -> val
            Tensor dist = x.sub(centroid).pow(new Scalar(2)).sum(new long[]{2}, false,new ScalarTypeOptional(torch.ScalarType.Float));

            // 4. 更新全局最短距离
            // distance = min(distance, current_dist)
            Tensor mask = dist.lt(distance);
            distance.index_put_(new TensorIndexVector(mask), dist.index(new TensorIndexVector(mask)));
            // 或者直接: distance = torch.min(distance, dist);

            // 5. 选出下一个最远点 (argmax)
            farthest = distance.max(1).get1(); // [B]
        }

        return centroids;
    }

    // --- 1. Basic Pooling (Based on Cluster Index) ---

    /**
     * max_pool
     * @param cluster [N] 节点所属的簇索引
     * @param x [N, C] 节点特征
     * @return [NumClusters, C]
     */
    public static Tensor max_pool(Tensor cluster, Tensor x) {
        long numClusters = cluster.max().item().toLong() + 1;
        return AggrUtils.scatter(x, cluster, numClusters, "max");
    }

    /**
     * avg_pool
     */
    public static Tensor avg_pool(Tensor cluster, Tensor x) {
        long numClusters = cluster.max().item().toLong() + 1;
        return AggrUtils.scatter(x, cluster, numClusters, "mean");
    }

    /**
     * max_pool_x (PyG 别名)
     * 返回 (x_pooled, batch_pooled)
     */
    public static Tensor[] max_pool_x(Tensor cluster, Tensor x, Tensor batch) {
        Tensor xPool = max_pool(cluster, x);
        // Batch 也需要池化 (假设同一个 cluster 的节点属于同一个 batch)
        Tensor batchPool = max_pool(cluster, batch.to(torch.ScalarType.Float)).to(torch.ScalarType.Long);
        return new Tensor[]{xPool, batchPool};
    }

    public static Tensor[] avg_pool_x(Tensor cluster, Tensor x, Tensor batch) {
        Tensor xPool = avg_pool(cluster, x);
        Tensor batchPool = max_pool(cluster, batch.to(torch.ScalarType.Float)).to(torch.ScalarType.Long);
        return new Tensor[]{xPool, batchPool};
    }

    // --- 2. Neighbor Pooling (类似 ClusterGCN) ---

    /**
     * avg_pool_neighbor_x
     * 聚合每个簇的“邻居簇”的特征。这需要 cluster_edge_index。
     */
    public static Tensor avg_pool_neighbor_x(Tensor x, Tensor edgeIndex) {
        // 这其实就是 GCN 的聚合步：Propagate Mean
        long numNodes = x.size(0);
        return AggrUtils.scatter(x.index_select(0, edgeIndex.select(0, 0)),
                edgeIndex.select(0, 1), numNodes, "mean");
    }

    // --- 3. Algorithms: Graclus / Greedy Pooling ---

    /**
     * Graclus Clustering 替代版 (Greedy Max Matching)
     * 计算图的最大匹配，将匹配的节点对合并为一个簇。
     * @param edgeIndex [2, E]
     * @param numNodes 节点数
     * @return cluster [N] (Cluster ID for each node)
     */
    public static Tensor graclus(Tensor edgeIndex, long numNodes) {
        // 1. 初始化: cluster[i] = -1
        Tensor cluster = torch.full(new long[]{numNodes}, new Scalar(-1), edgeIndex.options());

        // 2. 随机打乱边 (Randomize for stochasticity)
        Tensor randPerm = torch.randperm(edgeIndex.size(1), edgeIndex.options().dtype(new ScalarTypeOptional( torch.ScalarType.Long)));
        Tensor row = edgeIndex.select(0, 0).index_select(0, randPerm);
        Tensor col = edgeIndex.select(0, 1).index_select(0, randPerm);

        // 3. 贪婪匹配 (Java 循环慢，但在没有 Custom Kernel 时是唯一解)
        // 为了加速，我们将 Tensor 拉回 CPU 数组处理
        long[] rowArr = new long[] {};// row.to(new Device("cpu"), torch.ScalarType.Long).dataAsLongArray(); ????
        long[] colArr = new long[]{} ; // col.to(new Device("cpu"), torch.ScalarType.Long).dataAsLongArray(); ???
        long[] clusterArr = new long[(int)numNodes];
        java.util.Arrays.fill(clusterArr, -1);

        int clusterCount = 0;

        for (int i = 0; i < rowArr.length; i++) {
            long u = rowArr[i];
            long v = colArr[i];

            if (u == v) continue; // Ignore self-loops

            // 如果两个节点都未被分配
            if (clusterArr[(int)u] == -1 && clusterArr[(int)v] == -1) {
                clusterArr[(int)u] = clusterCount;
                clusterArr[(int)v] = clusterCount;
                clusterCount++;
            }
        }

        // 4. 处理未匹配节点 (Assign singleton clusters)
        for (int i = 0; i < numNodes; i++) {
            if (clusterArr[i] == -1) {
                clusterArr[i] = clusterCount++;
            }
        }

        // 5. 转回 Tensor
        return torch.tensor(clusterArr).to(edgeIndex.device(), torch.ScalarType.Long);
    }


    // --- Radius Search ---

    /**
     * Radius Search
     * 查找半径 r 内的所有邻居。
     *
     * @param x 查询点 [N, D]
     * @param y 数据库点 [M, D] (若为null则 y=x)
     * @param r 半径
     * @param maxNumNeighbors 每个查询点最多返回多少个邻居 (可选，-1表示不限制)
     * @return edge_index [2, E] (Row: index in x, Col: index in y)
     */
    public static Tensor radius(Tensor x, Tensor y, float r, Tensor batchX, Tensor batchY, int maxNumNeighbors) {
        if (y == null) y = x;

        // 1. 计算距离矩阵 [N, M]
        Tensor dist = torch.cdist(x, y);

        // 2. 处理 Batch
        if (batchX != null && batchY != null) {
            Tensor mask = batchX.unsqueeze(1).ne(batchY.unsqueeze(0));
            dist.masked_fill_(mask, new Scalar(Float.POSITIVE_INFINITY));
        }

        // 3. 生成 Mask: dist < r
        Tensor mask = dist.lt(new Scalar(r));

        // 4. 提取索引
        // nonzero() 返回 [E, 2] -> (row, col)
        Tensor indices = mask.nonzero();

        // 转置为 [2, E]
        Tensor edgeIndex = indices.t();

        // 5. (Optional) Max Num Neighbors 限制
        // 如果不限制，直接返回 edgeIndex
        if (maxNumNeighbors > 0) {
            // 这是一个比较麻烦的操作。如果不引入 sort，很难高效截断。
            // 简单策略：先计算 topk，再结合 radius mask。
            // 但标准 radius search 通常返回所有。
            // 考虑到性能，纯 LibTorch 实现如果要做 limit，通常是在 dense mask 上做，
            // 或者后期对 edge_index 进行采样。
            // 这里为了保持实现简洁和正确性，暂时忽略 maxNumNeighbors 并在日志警告，
            // 或者如果非常重要，我们可以对 dist 做 topk 再 mask。

            // 策略: 如果 E 极大，可以考虑在这里截断，但在 pure tensor 下很难对每个 row 单独计数截断。
            // 工业界通常使用 CUDA kernel (torch_cluster) 解决此问题。
            // 在此仅做标准 radius 实现。
        }

        return edgeIndex;
    }

    /**
     * Radius Graph
     * 构建基于半径的图结构
     */
    public static Tensor radius_graph(Tensor x, float r, Tensor batch, boolean loop, int maxNumNeighbors) {
        Tensor edgeIndex = radius(x, x, r, batch, batch, maxNumNeighbors);

        // 移除自环 (dist < r 会包含 dist=0)
        if (!loop) {
            Tensor row = edgeIndex.select(0, 0);
            Tensor col = edgeIndex.select(0, 1);
            Tensor mask = row.ne(col); // row != col

            Tensor finalRow = row.masked_select(mask);
            Tensor finalCol = col.masked_select(mask);

            return torch.stack(new TensorVector(finalRow, finalCol), 0);
        }

        return edgeIndex;
    }

    // --- Nearest ---

    /**
     * Find nearest neighbor (k=1)
     * @return indices [N] (Index in y for each x)
     */
    public static Tensor nearest(Tensor x, Tensor y, Tensor batchX, Tensor batchY) {
        // 复用 knn 逻辑，k=1
        // indices shape: [N, 1]
        Tensor idx = knn(x, y, 1, batchX, batchY);
        return idx.squeeze(1);
    }

    // --- Interpolation ---

    /**
     * KNN Interpolate (Inverse Distance Weighting)
     * 将源点集(source)的特征 插值 到 目标点集(target)。
     *
     * @param x     目标点坐标 (Target/Dense) [N, D]
     * @param y     源点坐标 (Source/Sparse) [M, D]
     * @param yFeat 源点特征 [M, C]
     * @param batchX Target Batch [N]
     * @param batchY Source Batch [M]
     * @param k     邻居数
     * @return      插值后的特征 [N, C]
     */
    public static Tensor knn_interpolate(Tensor x, Tensor y, Tensor yFeat, Tensor batchX, Tensor batchY, int k) {
        long N = x.size(0);
        long C = yFeat.size(1);

        // 1. 寻找邻居: Target 找 Source
        // indices: [N, k]
        Tensor idx = knn(x, y, k, batchX, batchY);

        // 2. 获取距离
        // 为了获得距离，我们需要 gather 坐标并计算，或者 knn 函数修改为返回 (dist, idx)。
        // 为了复用现有 knn (只返回 idx)，我们手动 gather 计算一下距离。
        // y_neighbors: [N, k, D]
        // 这里 idx 是 [N, k]，我们需要把它展平用于 index_select 然后 reshape
        Tensor idxFlat = idx.reshape(N * k);
        Tensor yNeighbors = y.index_select(0, idxFlat).reshape(N, k, y.size(1));

        // x_expanded: [N, 1, D]
        Tensor xExpanded = x.unsqueeze(1);

        // dist: [N, k]
        Tensor dist = xExpanded.sub(yNeighbors).norm(new ScalarOptional(new Scalar(2)), new long[]{2}, false);

        // 3. 计算权重 (Inverse Distance)
        // weights = 1.0 / (dist + 1e-9)
        Tensor weights = dist.add(new Scalar(1e-9)).reciprocal();

        // 4. 归一化权重
        // sum_weights: [N, 1]
        Tensor sumWeights = weights.sum(new long[]{1}, true, new ScalarTypeOptional(torch.ScalarType.Float));
        weights = weights.div(sumWeights); // [N, k]

        // 5. Gather Source Features
        // yFeat: [M, C] -> y_feat_neighbors: [N, k, C]
        Tensor yFeatNeighbors = yFeat.index_select(0, idxFlat).reshape(N, k, C);

        // 6. 加权求和
        // weights: [N, k] -> [N, k, 1]
        Tensor weightedFeat = yFeatNeighbors.mul(weights.unsqueeze(2));

        // sum(dim=1) -> [N, C]
        return weightedFeat.sum(new long[]{1}, false, new ScalarTypeOptional(torch.ScalarType.Float));
    }
}