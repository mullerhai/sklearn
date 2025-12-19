package torch.geometric.nn.norm;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
import torch.geometric.utils.AggrUtils;

/**
 * 4. GraphNorm
 * Applies normalization over the nodes of each graph in a batch.
 */
public class GraphNorm extends Module {
    private long inChannels;
    private Parameter weight; // gamma
    private Parameter bias;   // beta
    private Parameter meanScale; // alpha (learnable)
    private double eps = 1e-5;

    public GraphNorm(long inChannels) {
        super();
        this.inChannels = inChannels;

        // Gamma (init 1)
        this.weight = new Parameter(torch.ones(new long[]{inChannels}));
        // Beta (init 0)
        this.bias = new Parameter(torch.zeros(new long[]{inChannels}));
        // Alpha (init 1)
        this.meanScale = new Parameter(torch.ones(new long[]{inChannels}));

        register_parameter("weight", weight);
        register_parameter("bias", bias);
        register_parameter("meanScale", meanScale);
    }

    /**
     * @param x [N, C]
     * @param batch [N] (Optional, if null, treat as single graph)
     */
    public Tensor forward(Tensor x, Tensor batch) {
        // 如果 batch 为空，假设所有节点属于同一个图 (batch 全 0)
        if (batch == null) {
            batch = torch.zeros(new long[]{x.size(0)}, x.options().dtype(new ScalarTypeOptional(torch.ScalarType.Float));
        }

        long batchSize = batch.max().item().toLong() + 1;

        // 1. Calculate Mean per graph: [BatchSize, C]
        Tensor mean = AggrUtils.scatter(x, batch, batchSize, "mean");

        // 2. Center x (Apply alpha): x - alpha * mean[batch]
        // mean[batch] -> [N, C]
        Tensor meanExpanded = mean.index_select(0, batch);
        Tensor xCentered = x.sub(meanExpanded.mul(meanScale));

        // 3. Calculate Variance per graph
        // var = mean( (x - alpha*mean)^2 )
        // 注意：GraphNorm 标准实现通常用 centered x 计算方差
        Tensor var = AggrUtils.scatter(xCentered.pow(new Scalar(2)), batch, batchSize, "mean");

        // 4. Normalize
        // std = sqrt(var + eps)
        Tensor std = var.add(new Scalar(eps)).sqrt();
        Tensor stdExpanded = std.index_select(0, batch);

        Tensor xNorm = xCentered.div(stdExpanded);

        // 5. Affine: x_norm * gamma + beta
        return xNorm.mul(weight).add(bias);
    }
}