package torch.geometric.nn;//package org.gnn.framework.nn;

import org.bytedeco.javacpp.Pointer;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.utils.Scatter;
//import org.gnn.framework.utils.torch.geometric.utils.Scatter;

/**
 * 模仿 PyG 的 torch.geometric.nn.MessagePassing 基类
 */
public abstract class MessagePassing extends Module {

    protected String aggr; // "add", "mean", "max"
    protected String flow; // "source_to_target" (default)

    public MessagePassing(String aggr) {
        super();
        this.aggr = aggr;
        this.flow = "source_to_target";
    }

    public MessagePassing(Pointer p) {
        super(p);
    }
    /**
     * 核心传播方法
     * @param edgeIndex [2, E]
     * @param x [N, F] 节点特征
     */
    public Tensor propagate(Tensor edgeIndex, Tensor x) {
        long numNodes = x.size(0);

        // =========================================================================
        // 修正点 1: 使用 .select() 而不是 .index_select()
        // .select(0, 0) 表示在第 0 维取第 0 个元素，结果会自动降维
        // [2, E] -> [E] (这才是 index_select 需要的 1D 向量格式)
        // =========================================================================
        Tensor sourceIdx = edgeIndex.select(0, 0); // 对应 source (j)
        Tensor targetIdx = edgeIndex.select(0, 1); // 对应 target (i)

        // 2. 收集特征 (Lift)
        // x_j: 源节点特征 [E, F]
        // x.index_select(0, idx) 要求 idx 必须是 1D LongTensor
        Tensor x_j = x.index_select(0, sourceIdx);

        // x_i: 目标节点特征 [E, F]
        Tensor x_i = x.index_select(0, targetIdx);

        // 3. 生成消息 (Message)
        Tensor msg = message(x_j, x_i, edgeIndex);

        // 4. 聚合 (Aggregate) -> [N, F]
        Tensor out = aggregate(msg, targetIdx, numNodes);

        // 5. 更新 (Update)
        return update(out, x);
    }
    public Tensor propagate2(Tensor edgeIndex, Tensor x) {
        long numNodes = x.size(0);

        // 1. 区分源节点和目标节点索引
        // edgeIndex[0] 是 source (j), edgeIndex[1] 是 target (i)
        Tensor sourceIdx = edgeIndex.index_select(0, torch.tensor(0)); // row 0
        Tensor targetIdx = edgeIndex.index_select(0, torch.tensor(1)); // row 1

        // 2. 收集特征 (Lift)
        // x_j: 源节点特征 [E, F]
        Tensor x_j = x.index_select(0, sourceIdx);
        // x_i: 目标节点特征 [E, F] (有些层如 torch.geometric.nn.model.GAT 需要这个)
        Tensor x_i = x.index_select(0, targetIdx);

        // 3. 生成消息 (Message)
        Tensor msg = message(x_j, x_i, edgeIndex);

        // 4. 聚合 (Aggregate) -> [N, F]
        Tensor out = aggregate(msg, targetIdx, numNodes);

        // 5. 更新 (Update)
        return update(out, x);
    }

    /**
     * 构造消息，默认直接返回 x_j (如同 GCN)
     * 子类可以重写此方法 (如 torch.geometric.nn.model.GAT 加入 Attention)
     */
    public Tensor message(Tensor x_j, Tensor x_i, Tensor edgeIndex) {
        return x_j;
    }

    /**
     * 聚合消息
     */
    public Tensor aggregate(Tensor inputs, Tensor index, long dimSize) {
        return Scatter.scatter(inputs, index, dimSize, this.aggr);
    }

    /**
     * 更新节点嵌入，默认直接返回聚合结果
     */
    public Tensor update(Tensor inputs, Tensor x) {
        return inputs;
    }
}