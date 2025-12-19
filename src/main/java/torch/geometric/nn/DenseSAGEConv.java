package torch.geometric.nn;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;

public class DenseSAGEConv extends Module {
    private LinearImpl linRel;  // W1 (Self)
    private LinearImpl linRoot; // W2 (Neighbor)

    public DenseSAGEConv(long inChannels, long outChannels) {
        this.linRel = new LinearImpl(inChannels, outChannels);
        this.linRoot = new LinearImpl(inChannels, outChannels);
        register_module("linRel", linRel);
        register_module("linRoot", linRoot);
    }

    public Tensor forward(Tensor x, Tensor adj) {
        // 1. Neighbor torch.geometric.aggr.Aggregation: Mean(Neighbors)
        // A @ X -> Sum neighbors. To get Mean, divide by degree.
        Tensor deg = adj.sum(new long[]{2}, true,new ScalarTypeOptional()); // [B, N, 1]
        Tensor aggr = adj.matmul(x).div(deg.add(new Scalar(1e-6)));

        // 2. Update
        // Out = W_self * X + W_neighbor * Aggr
        return linRel.forward(aggr).add(linRoot.forward(x));
    }
}