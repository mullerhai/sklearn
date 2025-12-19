package torch.geometric.aggr;

import org.bytedeco.pytorch.Tensor;
import torch.geometric.utils.AggrUtils;
//import org.gnn.framework.utils.torch.geometric.utils.AggrUtils;

// 2. torch.geometric.aggr.MeanAggregation
public class MeanAggregation extends Aggregation {
    @Override
    public Tensor forward(Tensor x, Tensor index, long dimSize) {
        return AggrUtils.scatter(x, index, dimSize, "mean");
    }
}
