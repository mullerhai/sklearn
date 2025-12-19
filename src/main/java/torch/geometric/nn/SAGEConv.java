package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.*;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;


public class SAGEConv extends MessagePassing {
    // 使用 LinearImpl
    private LinearImpl linL;
    private LinearImpl linR;

    public SAGEConv(long inChannels, long outChannels) {
        super("mean");
        // 注意构造函数参数可能是 (in, out)
        this.linL = new LinearImpl(inChannels, outChannels);
        this.linR = new LinearImpl(inChannels, outChannels);

        register_module("linL", linL);
        register_module("linR", linR);
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        // 1. 聚合: [N, in] -> [N, in] (mean)
        Tensor aggrOut = propagate(edgeIndex, x);

        // 2. 变换: Wl * aggr + Wr * x
        Tensor neighborFeat = linL.forward(aggrOut);
        Tensor selfFeat = linR.forward(x);

        return neighborFeat.add(selfFeat);
    }
}
