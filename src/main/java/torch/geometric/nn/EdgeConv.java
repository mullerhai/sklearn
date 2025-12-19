package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;


public class EdgeConv extends MessagePassing {
    private SequentialImpl nn;

    public EdgeConv(long inChannels, long outChannels) {
        super("max");
        this.nn = new SequentialImpl();
        // 输入维度 x2
        nn.push_back(new LinearImpl(2 * inChannels, outChannels));
        nn.push_back(new ReLUImpl());
        nn.push_back(new LinearImpl(outChannels, outChannels));
        register_module("nn", nn);
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        return propagate(edgeIndex, x);
    }

    @Override
    public Tensor message(Tensor x_j, Tensor x_i, Tensor edgeIndex) {
        // 1. 计算差异: x_j - x_i
        Tensor diff = x_j.sub(x_i);

        // 2. 拼接: [x_i, x_j - x_i]
        // ！！！修正点：直接在构造函数中传入张量 ！！！
        TensorVector vec = new TensorVector(x_i, diff);

        // Cat dimension 1
        Tensor catFeat = torch.cat(vec, 1);

        // 3. MLP
        return nn.forward(catFeat);
    }
}
//public class torch.geometric.nn.EdgeConv extends torch.geometric.nn.MessagePassing {
//    private SequentialImpl nn; // MLP
//
//    public torch.geometric.nn.EdgeConv(long inChannels, long outChannels) {
//        super("max");
//        this.nn = new SequentialImpl();
//        // 输入维度 x2
//        nn.push_back(new LinearImpl(2 * inChannels, outChannels));
//        nn.push_back(new ReLUImpl());
//        nn.push_back(new LinearImpl(outChannels, outChannels));
//        register_module("nn", nn);
//    }
//
//    public Tensor forward(Tensor x, Tensor edgeIndex) {
//        return propagate(edgeIndex, x);
//    }
//
//    @Override
//    public Tensor message(Tensor x_j, Tensor x_i, Tensor edgeIndex) {
//        // Logic: cat([x_i, x_j - x_i], dim=1)
//        Tensor diff = x_j.sub(x_i);
//
//        // 重点：torch.cat 入参必须包裹
//        TensorVector vec = new TensorVector();
//        vec.put(x_i);
//        vec.put(diff);
//
//        Tensor catFeat = torch.cat(vec, 1); // dim 1
//        return nn.forward(catFeat);
//    }
//}