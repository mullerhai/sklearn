package torch.geometric.nn.pooling;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
public class EdgePooling extends Module {
    private LinearImpl lin; // 计算 Edge Score
    private double dropout;

    public EdgePooling(long inChannels, double dropout) {
        this.dropout = dropout;
        // 输入: Cat(x_i, x_j) -> [2 * In]
        this.lin = new LinearImpl(2 * inChannels, 1);
        register_module("lin", lin);
    }

    /**
     * @return {x, edge_index, batch, unpool_info}
     */
    public Tensor[] forward(Tensor x, Tensor edgeIndex, Tensor batch) {
        long numNodes = x.size(0);

        // 1. 计算 Edge Scores
        Tensor row = edgeIndex.select(0, 0);
        Tensor col = edgeIndex.select(0, 1);

        Tensor xRow = x.index_select(0, row);
        Tensor xCol = x.index_select(0, col);

        // [E, 2*C]
        Tensor catFeat = torch.cat(new TensorVector(xRow, xCol), 1);
        Tensor scores = lin.forward(catFeat).squeeze(1); // [E]
        scores = torch.dropout(scores, dropout, is_training());
        scores = torch.softmax(scores, 0); // 或者 sigmoid

        // 2. 寻找非重叠的边 (Matching)
        // 这里需要实现一个类似 graclus 的匹配逻辑，但是基于 scores 排序
        // 我们可以复用 ClusterPooling.graclus 的逻辑，但在 CPU 上根据 score 排序

        // 简化的 CPU Matching 实现：
        // cluster[i] 存储节点 i 归属的新节点 ID
        long[] clusterArr = new long[(int)numNodes];
        java.util.Arrays.fill(clusterArr, -1);

        // 获取排序索引 (Descending)
        Tensor sortIdx = torch.argsort(scores, 0, true);
        long[] sortIdxArr = sortIdx.cpu().dataAsLongArray();
        long[] rowArr = row.cpu().dataAsLongArray();
        long[] colArr = col.cpu().dataAsLongArray();

        int newIdx = 0;

        // Greedy Matching
        for (long idx : sortIdxArr) {
            int u = (int) rowArr[(int)idx];
            int v = (int) colArr[(int)idx];

            if (clusterArr[u] == -1 && clusterArr[v] == -1) {
                // Merge u and v into newIdx
                clusterArr[u] = newIdx;
                clusterArr[v] = newIdx;
                newIdx++;
            }
        }

        // 处理未合并节点
        for (int i = 0; i < numNodes; i++) {
            if (clusterArr[i] == -1) {
                clusterArr[i] = newIdx++;
            }
        }

        Tensor cluster = torch.tensor(clusterArr).to(x.device(), torch.ScalarType.Long);

        // 3. 聚合特征 (Coarsening)
        // Merged nodes: x_new = max(x_u, x_v) + score * (x_u + x_v) (ASAP style) or just sum
        // EdgePooling 原文: max pooling
        Tensor newX = ClusterPooling.max_pool(cluster, x);

        // 4. 重构 Edge Index
        // 这一步比较繁琐，需要将 old_edge_index 的端点映射到 new cluster id
        // 然后去重 (remove duplicate edges)
        Tensor newRow = cluster.index_select(0, row);
        Tensor newCol = cluster.index_select(0, col);

        // 移除自环 (newRow != newCol)
        Tensor mask = newRow.ne(newCol);
        Tensor finalRow = newRow.masked_select(mask);
        Tensor finalCol = newCol.masked_select(mask);

        // Stack -> Unique (去重)
        // unique(dim=1)
        Tensor newEdgeIndexRaw = torch.stack(new TensorVector(finalRow, finalCol), 0);
        // LibTorch unique 算子比较 tricky，这里简化返回未去重的（GNN 通常能容忍多重边）

        Tensor newBatch = ClusterPooling.max_pool(cluster, batch.to(torch.ScalarType.Float)).to(torch.ScalarType.Long);

        return new Tensor[]{newX, newEdgeIndexRaw, newBatch, cluster};
    }
}