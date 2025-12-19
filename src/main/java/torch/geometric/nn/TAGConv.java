package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.*;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;
import java.util.ArrayList;
import java.util.List;

public class TAGConv extends MessagePassing {
    private List<LinearImpl> lins;
    private int K;

    public TAGConv(long inChannels, long outChannels, int K) {
        super("add");
        this.K = K;
        this.lins = new ArrayList<>();

        // 为每一跳 k 创建一个线性层
        for (int k = 0; k <= K; k++) {
            LinearImpl lin = new LinearImpl(inChannels, outChannels);
            this.lins.add(lin);
            register_module("lin_" + k, lin);
        }
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        // 归一化部分略 (假设 norm 已经在 edge_weight 中或简化处理)
        // 此处简化：仅做特征传递

        Tensor out = lins.get(0).forward(x); // k=0 path

        Tensor currentX = x;
        for (int k = 1; k <= K; k++) {
            // 传播一次 (相当于乘一次 A)
            currentX = propagate(edgeIndex, currentX);

            // 变换并累加
            Tensor transformed = lins.get(k).forward(currentX);
            out = out.add(transformed);
        }
        return out;
    }
}