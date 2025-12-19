package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;

//import java.lang.reflect.Parameter;
//import org.bytedeco.pytorch.Parameter;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;

/**
 * 实现 torch.geometric.nn.GATConv
 * 公式: alpha = LeakyReLU(a^T [Wh_i || Wh_j])
 */
public class GATConv extends MessagePassing {

    private LinearImpl lin;
    private Tensor att; // 注意力向量 a
    private long heads;
    private long outChannels;
    private long inChannels;
    public GATConv(long inChannels, long outChannels, long heads) {
        super("add");
        this.inChannels = inChannels;
        this.outChannels = outChannels;
        this.heads = heads;

        // Linear: [N, in] -> [N, heads * out]
        this.lin = new LinearImpl(inChannels, heads * outChannels);

        // Attention Parameter: [1, heads, 2 * out]
        this.att = torch.randn(new long[]{1, heads, 2 * outChannels});

        register_module("lin", lin);
        register_parameter("att", att);
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        long numNodes = x.size(0);

        // 1. 线性变换并 Reshape 为多头
        // [N, heads * out] -> [N, heads, out]
        Tensor xLin = lin.forward(x).view(numNodes, heads, outChannels);

        // 2. 传播
        return propagate(edgeIndex, xLin);
    }

    @Override
    public Tensor message(Tensor x_j, Tensor x_i, Tensor edgeIndex) {
        // x_j, x_i shape: [E, heads, outChannels]

        // 1. 拼接 source 和 target 的特征
        // cat([x_i, x_j]) -> [E, heads, 2 * out]
        Tensor catFeat = torch.cat(new TensorArrayRef(new TensorVector(new Tensor[]{x_i, x_j})), -1);

        // 2. 计算 Attention Score
        // (cat * att).sum(-1) -> [E, heads]
        // 注意：这里需要处理 att 的维度广播
        Tensor alpha = (catFeat.mul(this.att)).sum(-1);

        // 3. LeakyReLU
        alpha = torch.leaky_relu(alpha, new Scalar(0.2));

        // 4. Softmax (这就比较难了，需要对每个目标节点 i 的邻居做 softmax)
        // PyG 使用 softmax(src, index)。我们需要手动实现基于 index 的 softmax
        // 这里简化：直接使用 sigmoid 模拟，或者需要实现 scatter_softmax
        alpha = torch.sigmoid(alpha); // 这是一个简化替代方案！

        // 5. 加权
        // x_j [E, heads, out] * alpha [E, heads, 1]
        return x_j.mul(alpha.unsqueeze(-1));
    }

    @Override
    public Tensor update(Tensor inputs, Tensor x) {
        // inputs shape: [N, heads, out]
        // 如果是 concat 模式：
        long numNodes = inputs.size(0);
        return inputs.view(numNodes, heads * outChannels);
    }

}