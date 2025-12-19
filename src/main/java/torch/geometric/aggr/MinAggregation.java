package torch.geometric.aggr;

import org.bytedeco.pytorch.Tensor;
import torch.geometric.utils.AggrUtils;
//import org.gnn.framework.utils.torch.geometric.utils.AggrUtils;

// 4. torch.geometric.aggr.MinAggregation
public class MinAggregation extends Aggregation {
    @Override
    public Tensor forward(Tensor x, Tensor index, long dimSize) {
        return AggrUtils.scatter(x, index, dimSize, "min");
    }
}
