package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.LinearImpl;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;

/**
 * 实现 torch.geometric.nn.GCNConv
 */
public class GCNConv extends MessagePassing {

    private LinearImpl lin;
    private long inChannels;
    private long outChannels;

    public GCNConv(org.bytedeco.javacpp.Pointer p) {
        super(p);
    }
    public GCNConv(long inChannels, long outChannels) {
        super("add"); // GCN 使用加法聚合
        this.inChannels = inChannels;
        this.outChannels = outChannels;

        // 注册参数 Linear
        this.lin = new LinearImpl(inChannels, outChannels);
        register_module("lin", lin);
    }

    // 前向传播
    public Tensor forward(Tensor x, Tensor edgeIndex) {
        // 1. 线性变换 X * Theta
        // Shape: [N, outChannels]
        Tensor xTransformed = lin.forward(x);

        // 2. 计算归一化系数 (类似于 PyG 的 gcn_norm)
        // 这里简化：假设 edgeIndex 已经包含了自环
        // Degree Matrix Calculation:
        Tensor row = edgeIndex.index_select(0, torch.tensor(0));
        Tensor col = edgeIndex.index_select(0, torch.tensor(1));

        // 计算度: degree[i] = sum(1 for neighbor)
        Tensor ones = torch.ones(new long[]{row.size(0)}, x.options());
        // 注意：计算的是 source 节点的度还是 target？通常 GCN 是对称归一化
        // 此处简化实现，仅做示意，未实现完整的 D^-0.5 * D^-0.5

        // 3. 开始传播
        // GCN 的 message 阶段其实就是传递加权后的 x
        return propagate(edgeIndex, xTransformed);
    }

    @Override
    public Tensor message(Tensor x_j, Tensor x_i, Tensor edgeIndex) {
        // 在标准的 GCN 中，这里应该乘以归一化系数 norm
        // msg = x_j * norm
        // 为了代码简洁，这里暂时假设 norm = 1 (即简单的 GraphSum)
        return x_j;
    }
}
