package torch.geometric.nn;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;

public class DenseGraphConv extends Module {
    private LinearImpl linRel;
    private LinearImpl linRoot;

    public DenseGraphConv(long inChannels, long outChannels) {
        this.linRel = new LinearImpl(inChannels, outChannels); // Neighbor
        this.linRoot = new LinearImpl(inChannels, outChannels); // Self
        register_module("linRel", linRel);
        register_module("linRoot", linRoot);
    }

    public Tensor forward(Tensor x, Tensor adj) {
        // Neighbor: A @ X
        Tensor neighbor = adj.matmul(x);

        return linRel.forward(neighbor).add(linRoot.forward(x));
    }
}