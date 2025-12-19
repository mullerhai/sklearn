package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.*;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;
import static org.bytedeco.pytorch.global.torch.*;

public class TransformerConv extends MessagePassing {
    private LinearImpl linKey, linQuery, linValue;
    private LinearImpl linSkip;
    private long heads;
    private long outChannels;

    public TransformerConv(long inChannels, long outChannels, long heads) {
        super("add"); // Base aggregation, but we control alpha manually
        this.heads = heads;
        this.outChannels = outChannels;

        linKey = new LinearImpl(inChannels, heads * outChannels);
        linQuery = new LinearImpl(inChannels, heads * outChannels);
        linValue = new LinearImpl(inChannels, heads * outChannels);
        linSkip = new LinearImpl(inChannels, heads * outChannels); // Skip connection

        register_module("linKey", linKey);
        register_module("linQuery", linQuery);
        register_module("linValue", linValue);
        register_module("linSkip", linSkip);
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        long numNodes = x.size(0);

        // Calculate Q, K, V
        Tensor k = linKey.forward(x).view(numNodes, heads, outChannels);
        Tensor q = linQuery.forward(x).view(numNodes, heads, outChannels);
        Tensor v = linValue.forward(x).view(numNodes, heads, outChannels);

        // Propagate needs specific Q and K/V
        // 这里为了简化，我们把 (k, v) 打包传给 message，或者在 message 里重新通过 index 取
        // 实际上 torch.geometric.nn.MessagePassing 很难传多个 Tensor，通常的做法是只传 V，
        // K 和 Q 在 message 内部通过 x_j 和 x_i 重新计算 (稍微慢点但结构清晰)

        // 重新策略：我们在 message 里直接用 x_i 和 x_j 计算
        Tensor out = propagate(edgeIndex, x); // 此处 x 还是原始特征

        // Residual connection
        Tensor skip = linSkip.forward(x);//.view(numNodes, heads, outChannels);
        return out.add(skip);
    }

    @Override
    public Tensor message(Tensor x_j, Tensor x_i, Tensor edgeIndex) {
        // x_j: neighbor features [E, In]
        // x_i: target features [E, In]

        long numEdges = x_j.size(0);

        // 1. Recalculate K_j, Q_i inside message (simplest implementation)
        Tensor K_j = linKey.forward(x_j).view(numEdges, heads, outChannels);
        Tensor Q_i = linQuery.forward(x_i).view(numEdges, heads, outChannels);
        Tensor V_j = linValue.forward(x_j).view(numEdges, heads, outChannels);

        // 2. Attention Score = (Q_i * K_j) / sqrt(d)
        // sum(-1) 做点积
        var alpha = Q_i.mul(K_j).sum(new long[]{ -1 }, false,new ScalarTypeOptional());

        // Scale by sqrt(out_channels)
        // 重点：new Scalar
        alpha = alpha.div(new Scalar(Math.sqrt(outChannels)));

        // 3. Softmax
        // 注意：这里需要 softmax over neighbors。
        // 由于我们没有实现 scatter_softmax，这里暂时用 sigmoid 模拟 (简化版)
        // 或者是标准的 softmax_v2 如果维度允许
        alpha = sigmoid(alpha); // Placeholder for softmax(alpha, index)

        // 4. Weight V_j
        // alpha [E, Heads] -> [E, Heads, 1]
        return V_j.mul(alpha.unsqueeze(-1));
    }

    @Override
    public Tensor update(Tensor inputs, Tensor x) {
        // inputs: [N, heads, out] -> [N, heads * out]
        return inputs.view(x.size(0), heads * outChannels);
    }
}
