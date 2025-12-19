package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.*;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;
import java.util.ArrayList;
import java.util.List;
import static org.bytedeco.pytorch.global.torch.*;

public class ARMAConv extends MessagePassing {
    private List<LinearImpl> initLins = new ArrayList<>();
    private List<LinearImpl> rootLins = new ArrayList<>();
    private int numStacks;
    private int numLayers;

    public ARMAConv(long inChannels, long outChannels, int numStacks, int numLayers) {
        super("add");
        this.numStacks = numStacks;
        this.numLayers = numLayers;

        for (int i = 0; i < numStacks; i++) {
            LinearImpl init = new LinearImpl(inChannels, outChannels);
            LinearImpl root = new LinearImpl(outChannels, outChannels);
            initLins.add(init);
            rootLins.add(root);
            register_module("init_" + i, init);
            register_module("root_" + i, root);
        }
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        // ARMA 包含多个独立的 Stack，最后求平均
        Tensor globalOut = null;

        for (int s = 0; s < numStacks; s++) {
            // 1. 初始化 X_0 = ReLU(lin(X))
            Tensor out = initLins.get(s).forward(x);
            out = relu(out);

            // 2. 递归更新 X_t = ReLU(Prop(X_{t-1}) + W * X_{t-1}) (简化版)
            for (int t = 0; t < numLayers; t++) {
                Tensor aggr = propagate(edgeIndex, out);
                Tensor root = rootLins.get(s).forward(out);

                // Skip connection logic specific to ARMA (simplified)
                out = relu(aggr.add(root));
            }

            if (globalOut == null) globalOut = out;
            else globalOut = globalOut.add(out);
        }

        // Average over stacks
        // 重点：new Scalar
        return globalOut.div(new Scalar(numStacks));
    }
}