package torch.geometric.nn.model;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
public class ARLinkPredictor extends Module {
    private EmbeddingImpl nodeEmb;
    private double margin;

    public ARLinkPredictor(long numNodes, long dim, double margin) {
        this.margin = margin;
        this.nodeEmb = new EmbeddingImpl(numNodes, dim);
        register_module("nodeEmb", nodeEmb);
    }

    public Tensor forward(Tensor x) {
        return nodeEmb.forward(x);
    }

    /**
     * Attract-Repel Loss
     * @param edgeIndex Positive edges [2, E]
     * @param negEdgeIndex Negative edges [2, E]
     */
    public Tensor loss(Tensor edgeIndex, Tensor negEdgeIndex) {
        Tensor z = nodeEmb.weight();

        // 1. Attraction Loss: ||z_u - z_v||^2
        Tensor u = z.index_select(0, edgeIndex.select(0, 0));
        Tensor v = z.index_select(0, edgeIndex.select(0, 1));
        Tensor distPos = u.sub(v).pow(new Scalar(2)).sum(new long[]{1}, false,new ScalarTypeOptional());
        Tensor attractLoss = distPos.mean();

        // 2. Repulsion Loss: max(0, margin - ||z_u - z_v||^2)
        Tensor uNeg = z.index_select(0, negEdgeIndex.select(0, 0));
        Tensor vNeg = z.index_select(0, negEdgeIndex.select(0, 1));
        Tensor distNeg = uNeg.sub(vNeg).pow(new Scalar(2)).sum(new long[]{1}, false,new ScalarTypeOptional());
        Tensor repelLoss = torch.relu(new Scalar(margin).sub(distNeg)).mean();

        return attractLoss.add(repelLoss);
    }
}