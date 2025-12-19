package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.*;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;

public class SGConv extends MessagePassing {
    private LinearImpl lin;
    private int K;

    public SGConv(long inChannels, long outChannels, int K) {
        super("add");
        this.K = K;
        this.lin = new LinearImpl(inChannels, outChannels);
        register_module("lin", lin);
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        Tensor xRun = x;
        // 连续传播 K 次，中间没有非线性变换
        for (int i = 0; i < K; i++) {
            xRun = propagate(edgeIndex, xRun);
        }
        // 最后只做一次线性变换
        return lin.forward(xRun);
    }
}