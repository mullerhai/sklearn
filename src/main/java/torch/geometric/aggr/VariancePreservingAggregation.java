package torch.geometric.aggr;//package org.gnn.framework.aggr;

import org.bytedeco.pytorch.*;
import torch.geometric.utils.AggrUtils;
//import org.gnn.framework.utils.torch.geometric.utils.AggrUtils;

public class VariancePreservingAggregation extends Aggregation {

    @Override
    public Tensor forward(Tensor x, Tensor index, long dimSize) {
        // 1. Sum torch.geometric.aggr.Aggregation
        Tensor agg = AggrUtils.scatter(x, index, dimSize, "sum");

        // 2. Compute Degree
        Tensor deg = AggrUtils.compute_degree(index, dimSize);
        deg = deg.clamp_min(new Scalar(1.0));

        // 3. Scale by 1 / sqrt(deg)
        // [Batch] -> [Batch, 1]
        Tensor scale = deg.sqrt().reciprocal().unsqueeze(1);

        return agg.mul(scale);
    }
}