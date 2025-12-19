package torch.geometric.aggr;

import org.bytedeco.pytorch.Tensor;
import torch.geometric.utils.AggrUtils;

/**
 * 2. torch.geometric.aggr.MulAggregation (Product)
 * 元素乘积聚合
 */
public class MulAggregation extends Aggregation {
    @Override
    public Tensor forward(Tensor x, Tensor index, long dimSize) {
        return AggrUtils.scatter(x, index, dimSize, "prod");
    }
}