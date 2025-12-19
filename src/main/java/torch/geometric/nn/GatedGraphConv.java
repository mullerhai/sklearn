package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.*;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;


public class GatedGraphConv extends MessagePassing {
    private GRUCellImpl gru;
    private int numLayers; // 循环次数

    public GatedGraphConv(long outChannels, int numLayers) {
        super("add");
        this.numLayers = numLayers;
        // 输入是聚合后的特征 (outChannels)，隐状态也是 outChannels
        this.gru = new GRUCellImpl(outChannels, outChannels);
        register_module("gru", gru);
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        Tensor h = x;

        // 循环 t 次
        for (int i = 0; i < numLayers; i++) {
            // 1. 聚合邻居: m = A * h
            Tensor m = propagate(edgeIndex, h);

            // 2. GRU 更新: h_new = GRU(input=m, hidden=h)
            h = gru.forward(m, h);
        }
        return h;
    }
}