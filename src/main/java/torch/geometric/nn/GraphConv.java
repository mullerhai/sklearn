package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.LinearImpl;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;

/**
 * 实现标准的 torch.geometric.nn.GraphConv
 * 公式: Out = Lin_Root(x) + Lin_Rel( Sum(Neighbors) )
 */
public class GraphConv extends MessagePassing {

    private LinearImpl linRoot; // 权重 W1: 处理自身 x
    private LinearImpl linRel;  // 权重 W2: 处理邻居聚合 sum(x_j)
    private long outChannels;

    public GraphConv(long inChannels, long outChannels) {
        // torch.geometric.nn.GraphConv 通常使用 "add" (sum) 聚合，也可以是 "mean"
        super("add");
        this.outChannels = outChannels;

        // 初始化两个独立的线性层
        this.linRoot = new LinearImpl(inChannels, outChannels);
        this.linRel = new LinearImpl(inChannels, outChannels);

        // 注册模块以便 PyTorch 追踪参数
        register_module("linRoot", linRoot);
        register_module("linRel", linRel);
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        // 1. 计算邻居聚合 (Aggregate Neighbors)
        // propagate 流程:
        // -> message(x_j) 返回 x_j
        // -> aggregate(msg) 对 x_j 求和 -> 得到 [N, inChannels]
        // -> update(aggr) 直接返回 -> 得到 aggrOut
        Tensor aggrOut = propagate(edgeIndex, x);

        // 2. 对邻居信息应用变换 W2
        // [N, in] -> [N, out]
        Tensor neighborFeat = linRel.forward(aggrOut);

        // 3. 对自身信息应用变换 W1
        // [N, in] -> [N, out]
        Tensor selfFeat = linRoot.forward(x);

        // 4. 融合两者 (Residual like connection)
        return neighborFeat.add(selfFeat);
    }

    @Override
    public Tensor message(Tensor x_j, Tensor x_i, Tensor edgeIndex) {
        // torch.geometric.nn.GraphConv 的消息极其简单，就是源节点特征
        // 如果这里要支持边权重 (Edge Weight)，就在这里做乘法: x_j * edge_weight
        return x_j;
    }

    // update 方法使用基类默认的 (直接返回 inputs) 即可
}